"""
Unit and schema validation tests for the  fraud data pipeline.

Covers:
1. Chronological deduplication of duplicate transaction IDs.
2. Quarantine/filtering of corrupted non-positive transaction amounts.
3. Preservation of MAR/MNAR missingness signals via binary indicator columns.
4. Strict Pandera schema enforcement against invalid categories, out-of-bounds
   scores, and unexpected columns.
"""

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from src.data.validate import CleanTransactionSchema, clean_and_validate_transactions


@pytest.fixture
def raw_transactions_fixture() -> pd.DataFrame:
    """
    Build a small, deterministic 4-row DataFrame simulating real pipeline messiness:
    - Row 0 & Row 1: Exact duplicate `tx_id` ("TX_00000001") to test deduplication.
    - Row 2: Corrupted negative `amount` (-12.00) to test invalid amount filtering.
    - Row 3: Valid high-value transaction with NaN `distance_from_home_km` and
             NaN `ip_risk_score` to test missingness flag creation and imputation.
    """
    return pd.DataFrame(
        {
            "tx_id": ["TX_00000001", "TX_00000001", "TX_00000002", "TX_00000003"],
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01 01:00:00",
                    "2026-01-01 01:05:00",  # Later duplicate timestamp (should be dropped)
                    "2026-01-01 02:00:00",
                    "2026-01-01 03:00:00",
                ]
            ),
            "user_id": [10_500, 10_500, 20_100, 30_200],
            "amount": [45.50, 45.50, -12.00, 199.99],
            "merchant_category": ["grocery", "grocery", "dining", "electronics"],
            "device_type": ["mobile_ios", "mobile_ios", "web", "web"],
            "account_age_days": [365, 365, 180, 730],
            "tx_count_1h": [1, 1, 3, 0],
            "distance_from_home_km": [5.2, 5.2, 10.0, np.nan],
            "ip_risk_score": [0.12, 0.12, 0.40, np.nan],
            "is_fraud": [0, 0, 1, 0],
        }
    )


def test_deduplication_and_negative_amount_filtering(
    raw_transactions_fixture: pd.DataFrame,
) -> None:
    """
    Verify that:
    1. Duplicate `tx_id`s are collapsed, keeping the earliest timestamp.
    2. Rows with `amount <= 0` are removed before model training.
    3. Audit statistics accurately track every dropped row.
    """
    df_clean, quarantined, stats = clean_and_validate_transactions(raw_transactions_fixture)

    # Audit counts must match expected removals (4 raw -> 1 dup -> 1 neg -> 2 clean)
    assert stats["raw_rows"] == 4
    assert stats["duplicates_removed"] == 1
    assert stats["invalid_amounts_removed"] == 1
    assert stats["clean_rows"] == 2

    # Only TX_00000001 and TX_00000003 should survive
    assert list(df_clean["tx_id"]) == ["TX_00000001", "TX_00000003"]

    # Confirm the earliest timestamp ("01:00:00") was kept over "01:05:00"
    kept_ts = df_clean.loc[df_clean["tx_id"] == "TX_00000001", "timestamp"].iloc[0]
    assert kept_ts == pd.Timestamp("2026-01-01 01:00:00")
    #verify quarantined rows and  reasons
    assert len(quarantined) == 2
    assert set (quarantined["quarantine_reason"]) == {
        "duplicate_tx_id",
        "non_positive_amount",
    }


def test_missingness_indicators_and_imputation(
    raw_transactions_fixture: pd.DataFrame,
) -> None:
    """
    Verify that MAR/MNAR missing values are flagged with binary indicators (0/1)
    BEFORE imputation replaces NaNs with numeric fallback values.
    """
    df_clean, quarantined, stats = clean_and_validate_transactions(raw_transactions_fixture)

    # Row 0 had no missing values -> both missingness flags must be 0
    clean_row = df_clean.loc[df_clean["tx_id"] == "TX_00000001"].iloc[0]
    assert clean_row["distance_missing"] == 0
    assert clean_row["ip_risk_missing"] == 0

    # Row 3 had NaN distance and NaN ip_risk_score -> both flags must be 1
    imputed_row = df_clean.loc[df_clean["tx_id"] == "TX_00000003"].iloc[0]
    assert imputed_row["distance_missing"] == 1
    assert imputed_row["ip_risk_missing"] == 1

    # Confirm deterministic imputation on ip_risk_score, while distance_from_home_km remains NaN until post-split
    assert pd.isna(imputed_row["distance_from_home_km"])
    assert not df_clean["ip_risk_score"].isna().any()


def test_schema_rejects_unknown_merchant_category(
    raw_transactions_fixture: pd.DataFrame,
) -> None:
    """
    Verify that Pandera raises SchemaErrors when an unseen category arrives
    (prevents silent one-hot/target encoding failures in production).
    """
    bad_df = raw_transactions_fixture.iloc[[0]].copy()
    bad_df["merchant_category"] = "unregistered_vendor"

    with pytest.raises(pandera.errors.SchemaErrors):
        CleanTransactionSchema.validate(bad_df, lazy=True)


def test_schema_rejects_out_of_bounds_ip_risk_score(
    raw_transactions_fixture: pd.DataFrame,
) -> None:
    """
    Verify that `ip_risk_score` outside [0.0, 1.0] fails schema validation.
    """
    bad_df = raw_transactions_fixture.iloc[[0]].copy()
    bad_df["ip_risk_score"] = 1.45  # Invalid probability > 1.0

    with pytest.raises(pandera.errors.SchemaErrors):
        CleanTransactionSchema.validate(bad_df, lazy=True)


def test_schema_rejects_unexpected_extra_columns(
    raw_transactions_fixture: pd.DataFrame,
) -> None:
    """
    Verify `strict = True` catches upstream schema drift (unexpected columns).
    """
    bad_df = raw_transactions_fixture.iloc[[0]].copy()
    bad_df["leaked_target_column"] = 1

    with pytest.raises(pandera.errors.SchemaErrors):
        CleanTransactionSchema.validate(bad_df, lazy=True)


def test_schema_rejects_zero_account_age_with_recent_transactions(
        raw_transactions_fixture: pd.DataFrame,
) -> None:
    bad_df = raw_transactions_fixture.copy()
    # Set first valid row to have tx_count_1h > 0 while  account_age_days === 0
    bad_df.loc[0, "tx_count_1h"] = 3
    bad_df.loc[0, "account_age_days"] = 0

    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        clean_and_validate_transactions(bad_df)

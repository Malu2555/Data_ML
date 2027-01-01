from pathlib import Path
import numpy as np
import pandas as pd


def generate_imbalanced_transactions(
    n_rows: int = 500_000,
    seed: int = 42,
    output_path: str = "data/raw/transactions_raw.parquet",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 1. Timestamps over 60 days (sorted with realistic bursts)
    start_ts = np.datetime64("2026-01-01T00:00:00")
    seconds_offset = np.sort(rng.integers(0, 60 * 24 * 3600, size=n_rows))
    timestamps = start_ts + seconds_offset.astype("timedelta64[s]")

    # 2. Entities & Categorical Features
    user_ids = rng.integers(10_000, 65_000, size=n_rows)
    merchant_categories = rng.choice(
        ["grocery", "electronics", "travel", "dining", "digital_goods", "utilities"],
        size=n_rows,
        p=[0.30, 0.15, 0.10, 0.25, 0.12, 0.08],
    )
    device_types = rng.choice(["mobile_ios", "mobile_android", "web", "pos"], size=n_rows)

    # 3. Skewed Financial & Behavioral Features
    amount = np.round(rng.lognormal(mean=3.6, sigma=1.15, size=n_rows), 2)
    account_age_days = rng.integers(1, 2500, size=n_rows)
    tx_count_1h = rng.poisson(lam=1.2, size=n_rows)
    distance_from_home_km = np.round(rng.exponential(scale=18.0, size=n_rows), 2)
    ip_risk_score = np.clip(rng.beta(a=1.5, b=8.0, size=n_rows), 0.0, 1.0)

    # 4. Non-Linear Fraud Log-Odds (~1.5% base rate + temporal drift)
    hour_of_day = (seconds_offset // 3600) % 24
    is_night = ((hour_of_day >= 0) & (hour_of_day <= 4)).astype(float)
    is_high_risk_cat = np.isin(merchant_categories, ["electronics", "digital_goods"]).astype(float)
    day_progress = seconds_offset / (60 * 24 * 3600)  # Subtle concept drift over 60 days

    logits = (
        -6.15
        + 0.85 * np.log1p(amount / 100.0)
        + 1.35 * is_night
        + 0.95 * is_high_risk_cat
        + 0.42 * np.maximum(0, tx_count_1h - 2)
        + 0.015 * np.minimum(distance_from_home_km, 200.0)
        + 3.10 * (ip_risk_score ** 2)
        - 0.0006 * account_age_days
        + 0.45 * day_progress
        + rng.normal(0, 0.35, size=n_rows)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-logits))
    is_fraud = rng.binomial(1, fraud_prob)

    df = pd.DataFrame(
        {
            "tx_id": [f"TX_{i:08d}" for i in range(n_rows)],
            "timestamp": timestamps,
            "user_id": user_ids,
            "amount": amount,
            "merchant_category": merchant_categories,
            "device_type": device_types,
            "account_age_days": account_age_days,
            "tx_count_1h": tx_count_1h,
            "distance_from_home_km": distance_from_home_km,
            "ip_risk_score": ip_risk_score,
            "is_fraud": is_fraud,
        }
    )

    # 5. Inject Realistic Data Engineering Messiness
    # A. Missing At Random (MAR): distance missing mostly on web transactions
    web_mask = (df["device_type"] == "web") & (rng.random(n_rows) < 0.25)
    df.loc[web_mask, "distance_from_home_km"] = np.nan

    # B. Missing Not At Random (MNAR): high-risk IPs occasionally mask scores
    mnar_mask = (df["ip_risk_score"] > 0.75) & (rng.random(n_rows) < 0.18)
    df.loc[mnar_mask, "ip_risk_score"] = np.nan

    # C. Corrupted negative amounts & duplicate rows (0.2% each)
    corrupt_idx = rng.choice(n_rows, size=int(n_rows * 0.002), replace=False)
    amounts = df["amount"].to_numpy(copy=True)
    amounts[corrupt_idx] *= -1
    df["amount"] = amounts

    dup_rows = df.sample(n=int(n_rows * 0.002), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows | Fraud rate: {df['is_fraud'].mean():.3%}")
    return df


if __name__ == "__main__":
    generate_imbalanced_transactions()

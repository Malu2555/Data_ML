"""
Statistical Audit & Exploratory Data Analysis.

Runs rigorous statistical verification on `transactions_clean.parquet` before
feature engineering or model training:
1. Temporal Drift Check: Weekly fraud rate stability across the 60-day window.
2. Non-Parametric Hypothesis Tests: Mann-Whitney U tests for skewed numeric
   features (`amount`, `distance_from_home_km`, `ip_risk_score`) comparing
   fraud vs. non-fraud distributions.
3. Categorical Independence: Chi-square tests of independence for
   `merchant_category`, `device_type`, and missingness flags (`distance_missing`,
   `ip_risk_missing`) against `is_fraud`.
4. Multicollinearity Diagnostics: Variance Inflation Factor (VIF) across numeric
   predictors to catch redundant features before linear/neural modeling.
5. Parametric Statistical Baseline: `statsmodels.api.Logit` with log-transformed
   skewed features to inspect p-values, 95% confidence intervals, and odds ratios.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


# %% 1. Load Validated Data
def load_clean_data(path: str = "data/processed/transactions_clean.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    print(f"Loaded {len(df):,} clean rows | Overall Fraud Rate: {df['is_fraud'].mean():.3%}\n")
    return df


# %% 2. Temporal Concept Drift Check (Weekly Cohorts)
def audit_temporal_drift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group transactions by ISO week to detect whether fraud prevalence shifts over time.
    Crucial for justifying a strict chronological train/val/test split over random k-fold.
    """
    temp = df.copy()
    temp["week"] = temp["timestamp"].dt.to_period("W").astype(str)

    weekly = (
        temp.groupby("week", as_index=False)
        .agg(
            tx_count=("tx_id", "count"),
            fraud_count=("is_fraud", "sum"),
            fraud_rate=("is_fraud", "mean"),
            median_amount=("amount", "median"),
        )
        .sort_values("week")
    )

    print("=== 1. TEMPORAL DRIFT AUDIT (WEEKLY FRAUD RATE) ===")
    print(weekly.to_string(index=False))
    print()
    return weekly


# %% 3. Non-Parametric Hypothesis Tests (Mann-Whitney U)
def audit_numeric_distributions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transaction amounts and distances are heavily right-skewed (lognormal/exponential),
    violating t-test normality assumptions. Use Mann-Whitney U to test whether
    fraudulent transactions come from a stochastically larger distribution.
    """
    numeric_cols = [
        "amount",
        "account_age_days",
        "tx_count_1h",
        "distance_from_home_km",
        "ip_risk_score",
    ]

    fraud_df = df[df["is_fraud"] == 1]
    legit_df = df[df["is_fraud"] == 0]

    records = []
    for col in numeric_cols:
        u_stat, p_val = stats.mannwhitneyu(
            fraud_df[col], legit_df[col], alternative="two-sided"
        )
        records.append(
            {
                "feature": col,
                "legit_median": round(float(legit_df[col].median()), 4),
                "fraud_median": round(float(fraud_df[col].median()), 4),
                "legit_iqr": round(
                    float(legit_df[col].quantile(0.75) - legit_df[col].quantile(0.25)), 4
                ),
                "fraud_iqr": round(
                    float(fraud_df[col].quantile(0.75) - fraud_df[col].quantile(0.25)), 4
                ),
                "mwu_p_value": f"{p_val:.3e}",
            }
        )

    summary = pd.DataFrame(records)
    print("=== 2. NUMERIC FEATURE AUDIT (MANN-WHITNEY U TEST) ===")
    print(summary.to_string(index=False))
    print()
    return summary


# %% 4. Categorical & Missingness Independence (Chi-Square Test)
def audit_categorical_associations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Test whether categorical variables and missingness indicators (`distance_missing`,
    `ip_risk_missing`) are statistically dependent on `is_fraud`.
    Significant p-values on missingness flags prove data is NOT Missing Completely
    at Random (MCAR) and justify keeping binary missing flags as model features.
    """
    cat_cols = [
        "merchant_category",
        "device_type",
        "distance_missing",
        "ip_risk_missing",
    ]

    records = []
    for col in cat_cols:
        contingency = pd.crosstab(df[col], df["is_fraud"])
        res = stats.chi2_contingency(contingency)
        chi2 = float(np.asarray(res[0]).item())
        p_val = float(np.asarray(res[1]).item())
        dof = int(np.asarray(res[2]).item())

        # Compute Cramér's V for effect size (Chi2 p-values are always tiny on 500k rows)
        n = float(contingency.to_numpy().sum())
        min_dim = min(contingency.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0

        records.append(
            {
                "feature": col,
                "chi2_stat": round(chi2, 2),
                "dof":  dof,
                "cramers_v": round(float(cramers_v), 4),
                "chi2_p_value": f"{p_val:.3e}",
            }
        )

    summary = pd.DataFrame(records)
    print("=== 3. CATEGORICAL & MISSINGNESS AUDIT (CHI-SQUARE + CRAMER'S V) ===")
    print(summary.to_string(index=False))
    print()
    return summary


# %% 5. Multicollinearity Check (Variance Inflation Factor)
def audit_multicollinearity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor (VIF) on continuous/count features.
    Rule of thumb: VIF > 5 indicates moderate multicollinearity; VIF > 10 is severe.
    """
    features = pd.DataFrame(
        {
            "log_amount": np.log1p(df["amount"].clip(lower=0)),
            "account_age_days": df["account_age_days"].astype(float),
            "tx_count_1h": df["tx_count_1h"].astype(float),
            "distance_from_home_km": df["distance_from_home_km"].astype(float),
            "ip_risk_score": df["ip_risk_score"].fillna(0.0).astype(float),
            "distance_missing": df["distance_missing"].astype(float),
            "ip_risk_missing": df["ip_risk_missing"].astype(float),
        }
    )
    # Guard against any remaining  inf or NaN
    features =  features.replace([np.inf, -np.inf], np.nan).fillna(
        features.median(numeric_only=True)
    )

    # statsmodels VIF requires an explicit constant column
    X_with_const = sm.add_constant(features)
    vif_data = [
        {
            "feature": col,
            "vif": round(float(variance_inflation_factor(X_with_const.values, idx)), 3),
        }
        for idx, col in enumerate(X_with_const.columns)
        if col != "const"
    ]

    vif_df = pd.DataFrame(vif_data).sort_values("vif", ascending=False)
    print("=== 4. MULTICOLLINEARITY AUDIT (VIF) ===")
    print(vif_df.to_string(index=False))
    print()
    return vif_df


# %% 6. Parametric Statistical Baseline (statsmodels Logit)
def fit_statsmodels_logit_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit an unregularized Maximum Likelihood Logistic Regression using `statsmodels`
    to inspect exact coefficient directions, standard errors, z-scores, p-values,
    and Odds Ratios (exp(beta)) with 95% confidence intervals.
    """
    # Engineer domain-aligned linear predictors
    hour_of_day = df["timestamp"].dt.hour
    log_amount = np.log1p(df["amount"].clip(lower=0) / 100.0)
    ip_risk = df["ip_risk_score"].fillna(0.0).astype(float)
    X = pd.DataFrame(
        {
            "log_amount": np.log1p(df["amount"].clip(lower=10) / 100.0),
            "log_amount_sq" : (log_amount - 0.693) ** 2,
            "is_night": ((hour_of_day >= 0) & (hour_of_day <= 4)).astype(float),
            "is_high_risk_cat": df["merchant_category"]
            .isin(["electronics", "digital_goods"])
            .astype(float),
            "account_age_days": df["account_age_days"].astype(float) / 365.0,
            "tx_count_1h": df["tx_count_1h"].astype(float),
            "distance_from_home_km": df["distance_from_home_km"].fillna(0.0).
            astype(float),
            "ip_risk_score": ip_risk,
            "ip_risk_sq" : (ip_risk - 0.5) ** 2,
            "distance_missing": df["distance_missing"].astype(float),
        }
    )
    # Guard against any remaining inf or NaN values
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median(numeric_only=True))

    X = sm.add_constant(X)
    y = df["is_fraud"].astype(float)

    # Fit GLM Binomial / Logit model
    logit_model = sm.Logit(y, X)
    result = logit_model.fit(disp=False)

    print("=== 5. STATSMODELS LOGIT SUMMARY ===")
    print(result.summary())
    print()

    # Convert log-odds coefficients into interpretable Odds Ratios + 95% CIs
    conf = result.conf_int()
    odds_ratios = pd.DataFrame(
        {
            "feature": result.params.index,
            "coef_log_odds": np.round(result.params.values, 4),
            "odds_ratio": np.round(np.exp(result.params.values), 4),
            "ci_lower_95": np.round(np.exp(conf[0].values), 4),
            "ci_upper_95": np.round(np.exp(conf[1].values), 4),
            "p_value": [f"{p:.3e}" for p in result.pvalues.values],
        }
    )

    print("=== 6. ODDS RATIOS & 95% CONFIDENCE INTERVALS ===")
    print(odds_ratios.to_string(index=False))
    print()
    return odds_ratios


# %% 7. Main Execution Entrypoint
def main() -> None:
    df = load_clean_data()
    audit_temporal_drift(df)
    audit_numeric_distributions(df)
    audit_categorical_associations(df)
    audit_multicollinearity(df)
    fit_statsmodels_logit_baseline(df)


if __name__ == "__main__":
    main()

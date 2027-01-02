# Statistical Audit: Linear vs Quadratic IP Risk Score

## 1. Objective
Evaluate  whether fraud log-odds scale linearly with  `ip_risk_score` or accelerate non-linearly at
 high  risk thresholds using    `statsmodels` MLE Logistic Regression (`sm.logit`).

 ## 2. Before: Linear Specification (`ip_risk_score`)
 *   **Assumption:** Every `+0.10` increase in `ip_risk_score` shifts fraud  log-odds by a constant amount (`beta_1 * 0.10`).
 *   **Limitation:** Treats a jump from `0.10 -> 0.20` identically to `0.85 -> 0.95`, underestimating extreme risk spikes.

## 3. After: Centered Quadratic Specification (`ip_risk_score`)
*   **Formula:** `ip-risk_sq =(`ip_risk_score - 0.5`) ** 2
*   **Behavior:** Allows marginal fraud  log-odds to accelerate at extreme scores (`slope =    beta_1  + 2 * beta_2 * (ip_risk - 0.5)`).
*    **Domain Rationale:** scores below `0.5` often reflect  benign noise ( shared mobile IPs), while scores above `0.7` indicate proxy farms or compromised hosts where fraud rises sharply.

## 4. Leakage & Stability Controls
*    **Fixed Midpoint (`0.5`):** Centering at  a deterministic  domain midpoint keeps `VIF < 5` without  computing  dataset-wide means  that leak test-set distributions.

## 5. Takeaway
Retain `ip-risk_sq` in the linear/logistic models if `beta_2 > 0` and `p>|z| < 0.05' otherwise,drop it for parsimony

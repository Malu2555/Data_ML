"""Utilities for evaluating imbalanced classification problems."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validate_inputs(
    y_true: ArrayLike,
    y_scores: ArrayLike,
    require_probabilities: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_s = np.asarray(y_scores, dtype=np.float64)

    if y_t.ndim != 1 or y_s.ndim != 1:
        raise ValueError("y_true and y_scores must be 1D arrays.")
    if y_t.shape[0] == 0:
        raise ValueError("Input arrays cannot be empty.")
    if y_t.shape[0] != y_s.shape[0]:
        raise ValueError("y_true and y_scores must have the same length.")
    if np.isnan(y_t).any() or np.isnan(y_s).any():
        raise ValueError("Inputs contain NaN values.")
    if np.isinf(y_t).any() or np.isinf(y_s).any():
        raise ValueError("Inputs contain infinite values.")
    if not np.all(np.isin(y_t, [0.0, 1.0])):
        raise ValueError("y_true must contain only binary values (0 or 1).")
    if require_probabilities and (
        np.less(y_s, 0.0).any() or np.greater(y_s, 1.0).any()
    ):
        raise ValueError("Probabilities must be in the range [0.0, 1.0].")

    return y_t.astype(np.int64), y_s


def precision_recall_f1(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float = 0.5,
) -> tuple[float, float, float]:
    """Compute binary precision, recall, and F1 with zero-division safety."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")

    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)
    y_pred = (y_p >= threshold).astype(np.int64)

    tp = int(np.sum((y_t == 1) & (y_pred == 1)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))
    fn = int(np.sum((y_t == 1) & (y_pred == 0)))
    

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return float(precision), float(recall), float(f1)


def pr_auc_score(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Compute Average Precision (area under the step-wise PR curve) matching sklearn."""
    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)

    total_positives = int(np.sum(y_t == 1))
    if total_positives == 0:
        return 0.0

    # Sort descending by predicted probability; break ties deterministically
    desc_idx = np.argsort(y_p * -1.0, kind="stable")
    y_t_sorted = y_t[desc_idx]
    y_p_sorted = y_p[desc_idx]

    # Group by unique threshold indices (end of each tied score block)
    distinct_idx = np.where(np.diff(y_p_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_t_sorted.size - 1]

    tps = np.cumsum(y_t_sorted)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    precisions = tps / (tps + fps)
    recalls = tps / total_positives

    # Prepend recall=0, precision=1 anchor point
    recalls = np.r_[0.0, recalls]
    precisions = np.r_[1.0, precisions]

    return float(np.sum(np.diff(recalls) * precisions[1:]))


def brier_score(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Compute Brier score (mean squared error of predicted probabilities)."""
    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)
    return float(np.mean((y_p - y_t) ** 2))


def precision_at_k(y_true: ArrayLike, y_prob: ArrayLike, k: int) -> float:
    """Compute precision among the top-k highest-risk predictions."""
    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)
    if k <= 0 or k > len(y_t):
        raise ValueError(f"k must be between 1 and {len(y_t)}.")

    top_k_idx = np.argsort(y_p * -1.0, kind="stable")[:k]
    return float(np.mean(y_t[top_k_idx] == 1))

def specificity_score(
        y_true: ArrayLike,
        y_prob: ArrayLike,
        threshold: float = 0.5,
) -> float:
    """Compute specificity (True Negative Rate) : TN/ (TN + FP)."""

    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between  0.0 and 1.0.")
    y_t,y_p = _validate_inputs(y_true,y_prob,require_probabilities=True)
    y_pred = (y_p >= threshold).astype(np.int64)

    tn = int(np.sum((y_t == 0) & (y_pred == 0)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))

    specificity = tn / (tn + fp) if  (tn + fp) > 0 else 0.0
    return float(specificity)


def f_beta_score(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    beta: float = 1.0,
    threshold: float = 0.5,
) -> float:
    """Compute binary F-beta score: (1 + beta^2) * p * R / (beta^2 * p + R)."""
    if beta <= 0.0:
        raise ValueError("beta must be strictly greater than 0.0")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between  0.0 and 1.0.")

    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)
    y_pred = (y_p >= threshold).astype(np.int64)

    tp = int(np.sum((y_t == 1) & (y_pred == 1)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))
    fn = int(np.sum((y_t == 1) & (y_pred == 0)))

    beta_sq = beta **2
    denom = (1.0 + beta_sq) * tp + beta_sq * fn + fp
    #Using the formula above (direct confusion matrix formula) avoids intermediate 0 /0 edge cases
    # when precision or recall is zero

    if denom == 0.0:
         return 0.0
    return float(((1.0 + beta_sq) * tp) / denom)

def matthews_corrcoef(
        y_true: ArrayLike,
        y_prob: ArrayLike,
        threshold: float = 0.5,
) -> float:
    """Compute Matthews Correlation Coefficient(MCC) in [-1.0, 1.0]."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")

    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)
    y_pred = (y_p >= threshold).astype(np.int64)

    # Extract all four confusion matrix quadrants as  python ints to  prevent int32 overflow
    tp = int(np.sum((y_t == 1) & (y_pred == 1)))
    tn = int(np.sum((y_t == 0) & (y_pred == 0)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))
    fn = int(np.sum((y_t == 1) & (y_pred == 0)))

    # Return 0.0 if any row/column sum is zero ( e.g model predicts only one class)
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denom == 0.0:
        return 0.0

    return float(((tp * tn) - (fp * fn)) / denom)

def expected_calibration_error(
        y_true: ArrayLike,
        y_prob: ArrayLike,
        n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform  probability bins"""
    if n_bins < 1:
        raise ValueError("n_bins must be atleast 1.")

    y_t, y_p = _validate_inputs(y_true, y_prob, require_probabilities=True)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_t)

    for i in range(n_bins):
        #Include right boundary (1.0) only  in the final  bin so exact 1.0 scores aren't dropped
        if i == n_bins - 1:
            mask = (y_p >= bin_edges[i]) & (y_p <= bin_edges[i + 1])
        else:
            mask = (y_p >= bin_edges[i]) & (y_p < bin_edges [i + 1])

        bin_count = int(np.sum(mask))
        if bin_count > 0:
            # Weight each bin's calibration gap  by its share of total transactions
            avg_confidence = float( np.mean(y_p[mask]))
            avg_accuracy = float(np.mean(y_t[mask]))
            ece += (bin_count / n_total) * abs(avg_confidence - avg_accuracy)
    return float(ece)
    """Casting tp, tn, fp and fn to native Python int before multiplying inside denom is
    especially valuable on large imbalanced datasets-It avoids silent 32-bit integer overflow on
    Windows Numpy builds"""

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)

from src.metrics.imbalanced import (
    brier_score,
    pr_auc_score,
    precision_at_k,
    precision_recall_f1,
    specificity_score,
    f_beta_score,
    expected_calibration_error,
    matthews_corrcoef,
)


def test_matches_sklearn_on_imbalanced_data() -> None:
    rng = np.random.default_rng(123)
    y_true = rng.binomial(1, 0.02, size=5_000)
    # Generate realistic scores correlated with true positives
    y_prob = np.clip(
        y_true * rng.uniform(0.3, 0.99, size=5_000)
        + (1 - y_true) * rng.beta(1.2, 15.0, size=5_000),
        0.0,
        1.0,
    )

    p, r, f1 = precision_recall_f1(y_true, y_prob, threshold=0.5)
    assert np.isclose(p, precision_score(y_true, y_prob >= 0.5, zero_division=0))
    assert np.isclose(r, recall_score(y_true, y_prob >= 0.5, zero_division=0))
    assert np.isclose(f1, f1_score(y_true, y_prob >= 0.5, zero_division=0))

    assert np.isclose(pr_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob))
    assert np.isclose(brier_score(y_true, y_prob), brier_score_loss(y_true, y_prob))


def test_tied_probabilities_match_sklearn() -> None:
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    y_prob = np.array([0.8, 0.8, 0.5, 0.5, 0.5, 0.2, 0.2, 0.1])

    assert np.isclose(pr_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob))


def test_all_zero_predictions_edge_case() -> None:
    y_true = np.array([0, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.05, 0.3, 0.01])

    p, r, f1 = precision_recall_f1(y_true, y_prob, threshold=0.5)
    assert (p, r, f1) == (0.0, 0.0, 0.0)


def test_no_positive_ground_truth_edge_case() -> None:
    y_true = np.array([0, 0, 0, 0])
    y_prob = np.array([0.9, 0.4, 0.2, 0.1])

    assert pr_auc_score(y_true, y_prob) == 0.0
    assert precision_at_k(y_true, y_prob, k=2) == 0.0


def test_precision_at_k() -> None:
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.95, 0.85, 0.70, 0.60, 0.20])

    # Top 3 scores correspond to indices 1 (1), 2 (1), 3 (0) -> 2/3
    assert np.isclose(precision_at_k(y_true, y_prob, k=3), 2.0 / 3.0)


@pytest.mark.parametrize(
    "y_true,y_prob",
    [
        ([], []),
        ([1, 0], [0.5]),
        ([1, np.nan], [0.5, 0.2]),
        ([1, 2], [0.5, 0.2]),
        ([1, 0], [1.2, 0.2]),
        ([1, 0], [-0.1, 0.2]),
    ],
)
def test_invalid_inputs_raise_value_error(y_true: list, y_prob: list) -> None:
    with pytest.raises(ValueError):
        precision_recall_f1(y_true, y_prob)

def test_specificity_score_basic() -> None:
    y_true = [0,0,0,1,1]
    y_prob = [0.1,0.4,0.8,0.9,0.2]
    #At threshold = 0.5 -> y_pred = [0,0,1,1,0]
    assert specificity_score(y_true,y_prob, threshold = 0.5) == pytest.approx(2.0 / 3.0)

def test_specificity_score_custom_threshold() -> None:
    y_true = [0,0,0,1]
    y_prob = [0.2,0.6,0.7,0.9]
    #At threshold = 0.65 -> y_pred = [0,0,1,1] -> TN = 2, FP = 1 -> 2/3
    assert specificity_score(y_true, y_prob, threshold = 0.65) == pytest.approx(2.0 / 3.0)

def test_specificity_score_zero_negatives() -> None:
    with pytest.raises(ValueError, match="threshold"):
        specificity_score([0, 1], [0.2, 0.8], threshold = 1.5)

def test_f_beta_score_f1_equivalence() -> None:
    y_true = [1, 1, 0, 0, 1]
    y_prob = [0.9, 0.2, 0.8, 0.1, 0.7]
    # At threshold= 0.5 -> y_pred = [1,0,1,0,1] -> TP=2, FP=1, FN=1 -> F1 = 4 /6
    assert f_beta_score(y_true, y_prob, beta= 1.0, threshold = 0.5) == pytest.approx(2.0 / 3.0)

def test_f_beta_score_recall_weighted_f2() -> None:
    y_true = [1, 1, 0, 0, 1]
    y_prob = [0.9, 0.2, 0.8, 0.1, 0.7]
    # At threshold= 0.5 -> y_pred = [1,0,1,0,1] -> TP=2,FP=1,FN=1 ->F1 = 4 /6
    assert f_beta_score(y_true,y_prob, beta=2.0, threshold=0.5) == pytest.approx(10.0 /15.0)

def test_f_beta_score_zero_predictions_and_positives() -> None:
    y_true = [0, 0, 0]
    y_prob = [0.1, 0.2, 0.3]
    assert f_beta_score(y_true,y_prob, beta= 2.0) == 0.0

def test_f_beta_score_invalid_params() -> None:
    with pytest.raises(ValueError,match="beta"):
        f_beta_score([0, 1], [0.2, 0.8], beta=0.0)
    with pytest.raises(ValueError, match="threshold"):
        f_beta_score([0 , 1], [0.2, 0.8], beta=1.0,threshold= -0.1)

def test_matthews_corrcoef_perfect_and_inverse() -> None:
    y_true = [0, 0, 1, 1]
    assert matthews_corrcoef(y_true, [0.1, 0.2, 0.8, 0.9], threshold=0.5) == pytest.approx(1.0)
    assert matthews_corrcoef(y_true, [0.9, 0.8, 0.1, 0.2], threshold=0.5) == pytest.approx(-1.0)


def test_matthews_corrcoef_imbalanced_case() -> None:
    y_true = [0, 0, 0, 0, 1, 1]
    y_prob = [0.1, 0.2,0.8,0.3,0.9,0.4]
    # At threshold=0.5 -> y_pred = [0,0,1,0,1,0] -> TP=1,TN=3,FP=1,FN=1
    # numerator = (1 * 3) - (1 * 1) = 2: denom = sqrt( 2* 2 * 4 * 4 * 4) = 8 -> 2 / 8 = 0.25
    assert matthews_corrcoef(y_true, y_prob, threshold= 0.5) == pytest.approx(0.25)


def test_mathews_corrcoef_single_class_prediction_returns_zero() -> None:
    y_true = [0, 0, 1, 1]
    # All predictions are 0 -> TP=0, FP=0 -> Denominator is 0 -> returns 0.0 safely
    assert matthews_corrcoef(y_true, [0.1, 0.2, 0.3, 0.4], threshold=0.5) == 0.0    

def test_matthews_corrcoef_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="threshold"):
        matthews_corrcoef([0, 1], [0.2, 0.8], threshold = 1.2)


def test_expected_calibration_error_perfect_calibration() -> None:
    # Bin [0.2, 0.4] : avg_conf = 0.25, actual fraud rate = 1/4= 0.25 -> gap = 0.0
    # Bin [0.6, 0.8]  : avg_conf = 0.75, actual  fraud rate = 3/4 = 0.75 -> gap = 0.0
    y_true = [1, 0, 0, 0, 1, 1, 1, 0]
    y_prob= [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75]
    assert expected_calibration_error(y_true, y_prob, n_bins=5) == pytest.approx(0.0)


def test_expected_calibration_error_known_gap_and_boundary() -> None:
    # 2 bins: [0.0, 0.5] and [0.5, 1.0] ( verifies exact 1.0 is  included in the last bin)
    y_true = [0, 1, 0, 1]
    y_prob = [0.1, 0.3, 0.8, 1.0]
    # Bin 1 [0.0,0.5] : 2 items,avg_conf = 0.2, avg_acc = 0.5 -> weight 0.5 * /0.2 - 0.5/ = 0.15
    # Bin 2 [0.5, 1.0]: 2 items, avg_conf = 0.9, avg_acc = 0.5 -> weight 0.5 * /0.9 - 0.5/ = 0.20
    # Total ECE = 0.15 + 0.20 = 0.35
    assert expected_calibration_error(y_true, y_prob, n_bins=2) == pytest.approx(0.35)

def test_expected_calibration_error_invalid_bins() -> None:
        with pytest.raises(ValueError, match="n_bins"):
            expected_calibration_error([0, 1], [0.2, 0.8], n_bins=0)


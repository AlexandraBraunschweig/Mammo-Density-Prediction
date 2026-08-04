"""Metric behaviour, checked against cases where the answer is known by hand."""

import numpy as np
import pytest

from mammo.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    confusion_matrix,
    decode_expected,
    expected_calibration_error,
    macro_auc,
    odds_ratio_ci,
    ordinal_metrics,
    quadratic_weighted_kappa,
    temperature_scale,
    wilson_interval,
)


def test_kappa_is_one_for_perfect_agreement():
    y = [0, 1, 2, 3, 0, 1, 2, 3]
    assert quadratic_weighted_kappa(y, y) == pytest.approx(1.0)


def test_kappa_is_zero_when_prediction_ignores_the_input():
    # Predicting a constant carries no information, whatever the class balance.
    y_true = [0, 0, 1, 1, 2, 2, 3, 3]
    assert quadratic_weighted_kappa(y_true, [1] * 8) == pytest.approx(0.0, abs=1e-9)


def test_kappa_punishes_distant_errors_harder():
    y_true = [0, 0, 0, 0]
    near = quadratic_weighted_kappa(y_true + [3], [1, 0, 0, 0, 3])
    far = quadratic_weighted_kappa(y_true + [3], [3, 0, 0, 0, 3])
    assert far < near, "confusing A with D must cost more than confusing A with B"


def test_ordinal_metrics_separates_exact_from_within_one():
    metrics = ordinal_metrics([0, 1, 2, 3], [0, 2, 2, 1])
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["within_one_accuracy"] == pytest.approx(0.75)
    assert metrics["mean_absolute_error"] == pytest.approx(0.75)
    assert metrics["n"] == 4


def test_balanced_accuracy_ignores_class_imbalance():
    # 90 of class 0, 10 of class 1; predicting all-zero scores 0.5, not 0.9.
    y_true = [0] * 90 + [1] * 10
    assert balanced_accuracy(y_true, [0] * 100, n_classes=2) == pytest.approx(0.5)


def test_balanced_accuracy_skips_absent_classes():
    assert balanced_accuracy([0, 0, 1], [0, 0, 1], n_classes=4) == pytest.approx(1.0)


def test_decode_expected_uses_the_posterior_mean():
    # Mass split between the two ends should land in the middle, where argmax cannot.
    probabilities = np.array([[0.5, 0.0, 0.0, 0.5]])
    assert decode_expected(probabilities)[0] == 2  # mean 1.5 -> digitize -> class 2
    assert probabilities.argmax() in (0, 3)


def test_decode_expected_matches_argmax_on_confident_rows():
    probabilities = np.eye(4)
    assert list(decode_expected(probabilities)) == [0, 1, 2, 3]


def test_confusion_matrix_counts_rows_as_truth():
    matrix = confusion_matrix([0, 0, 1], [0, 1, 1], n_classes=2)
    assert matrix.tolist() == [[1, 1], [0, 1]]


def test_macro_auc_is_one_for_a_separating_score():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    assert macro_auc(y_true, probabilities, n_classes=2) == pytest.approx(1.0)


def test_calibration_error_is_zero_when_confidence_matches_accuracy():
    confidence = np.full(100, 0.8)
    correct = np.array([1.0] * 80 + [0.0] * 20)
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.0, abs=1e-9)


def test_calibration_error_grows_with_overconfidence():
    confidence = np.full(100, 1.0)
    correct = np.array([1.0] * 50 + [0.0] * 50)
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.5, abs=1e-6)


def test_temperature_above_one_softens_the_distribution():
    log_probabilities = np.log([[0.7, 0.1, 0.1, 0.1]])
    softened = temperature_scale(log_probabilities, 2.0)
    sharpened = temperature_scale(log_probabilities, 0.5)
    assert softened.max() < 0.7 < sharpened.max()
    assert softened.sum() == pytest.approx(1.0)


def test_wilson_interval_brackets_the_estimate():
    low, high = wilson_interval(5, 100)
    assert low < 0.05 < high
    assert low > 0.0


def test_wilson_interval_stays_valid_at_zero_successes():
    low, high = wilson_interval(0, 50)
    assert low >= 0.0
    assert 0.0 <= high < 1.0


def test_odds_ratio_is_one_for_identical_risk():
    ratio, low, high, _ = odds_ratio_ci(10, 90, 10, 90)
    assert ratio == pytest.approx(1.0)
    assert low < 1.0 < high


def test_minimum_detectable_odds_ratio_shrinks_with_more_events():
    _, _, _, small = odds_ratio_ci(10, 90, 10, 90)
    _, _, _, large = odds_ratio_ci(100, 900, 100, 900)
    assert large < small, "a bigger sample must be able to detect a smaller effect"


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(0)
    values = rng.normal(size=500)
    low, high = bootstrap_ci(lambda idx: float(values[idx].mean()), len(values), n_boot=200)
    assert low < values.mean() < high

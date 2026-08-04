"""Metrics for an ordered four-point grading task, plus the uncertainty helpers.

Plain accuracy treats every mistake alike, which is wrong for BI-RADS: grading an
almost-entirely-fatty breast as extremely dense is a different kind of error from
confusing the two middle grades. The functions here keep that distinction.
"""

from __future__ import annotations

import numpy as np

from .config import NUM_CLASSES


def quadratic_weighted_kappa(y_true, y_pred, n_classes: int = NUM_CLASSES) -> float:
    """Cohen's kappa with quadratic penalties, the standard metric for ordered grades.

    Chance agreement is subtracted out, so a model that only ever predicts the majority
    class scores zero however common that class is.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    observed = np.zeros((n_classes, n_classes))
    for true, pred in zip(y_true, y_pred):
        observed[true, pred] += 1

    weights = (np.arange(n_classes)[:, None] - np.arange(n_classes)[None, :]) ** 2
    weights = weights / (n_classes - 1) ** 2

    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
    denominator = (weights * expected).sum()
    if denominator == 0:
        return float("nan")
    return float(1.0 - (weights * observed).sum() / denominator)


def ordinal_metrics(y_true, y_pred) -> dict:
    """Accuracy plus the ordinal-aware measures that plain accuracy hides."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    distance = np.abs(y_true - y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float((distance == 0).mean()),
        "within_one_accuracy": float((distance <= 1).mean()),
        "mean_absolute_error": float(distance.mean()),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(y_true, y_pred),
    }


def balanced_accuracy(y_true, y_pred, n_classes: int = NUM_CLASSES) -> float:
    """Mean per-class recall - the class distribution here is roughly 8:1."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    recalls = [
        (y_pred[y_true == c] == c).mean() for c in range(n_classes) if (y_true == c).any()
    ]
    return float(np.mean(recalls)) if recalls else float("nan")


def macro_auc(y_true, probabilities, n_classes: int = NUM_CLASSES) -> float:
    """One-vs-rest macro AUC, skipping classes absent from the subset."""
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true, dtype=int)
    scores = []
    for c in range(n_classes):
        binary = (y_true == c).astype(int)
        if binary.min() == binary.max():
            continue
        scores.append(roc_auc_score(binary, probabilities[:, c]))
    return float(np.mean(scores)) if scores else float("nan")


def confusion_matrix(y_true, y_pred, n_classes: int = NUM_CLASSES) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true, pred in zip(np.asarray(y_true, int), np.asarray(y_pred, int)):
        matrix[true, pred] += 1
    return matrix


def expected_class(probabilities) -> np.ndarray:
    """Posterior mean grade - the ordinal read of a softmax over ordered classes."""
    probabilities = np.asarray(probabilities, dtype=float)
    return probabilities @ np.arange(probabilities.shape[1])


def decode_expected(probabilities) -> np.ndarray:
    """Grade by thresholding the posterior mean instead of taking the argmax.

    A case split evenly between B and D should be graded C; argmax picks an end.
    """
    return np.digitize(expected_class(probabilities), [0.5, 1.5, 2.5])


def expected_calibration_error(confidence, correct, n_bins: int = 15) -> float:
    """Gap between confidence and accuracy, averaged over equal-width bins."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.sum() == 0:
            continue
        error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def entropy(probabilities) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    return -(probabilities * np.log(np.clip(probabilities, 1e-12, None))).sum(axis=1)


def bootstrap_ci(metric_fn, n_samples: int, n_boot: int = 1000, seed: int = 0):
    """Percentile bootstrap interval. ``metric_fn(idx)`` scores one resample."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        value = metric_fn(rng.integers(0, n_samples, n_samples))
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def wilson_interval(successes: int, total: int, z: float = 1.96):
    """Wilson score interval - well behaved for the small, rare-event subgroups here."""
    if total == 0:
        return float("nan"), float("nan")
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return float(centre - margin), float(centre + margin)


def odds_ratio_ci(a: int, b: int, c: int, d: int, z: float = 1.96):
    """Odds ratio for ``[[a, b], [c, d]]`` with a Woolf log-scale interval.

    Also returns the smallest odds ratio the sample could detect at 80% power, which is
    what separates "no effect" from "not enough events to see one".
    """
    if min(a, b, c, d) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    ratio = (a / b) / (c / d)
    standard_error = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    low = float(np.exp(np.log(ratio) - z * standard_error))
    high = float(np.exp(np.log(ratio) + z * standard_error))
    min_detectable = float(np.exp((1.96 + 0.8416) * standard_error))
    return float(ratio), low, high, min_detectable


def temperature_scale(log_probabilities, temperature: float) -> np.ndarray:
    """Sharpen (T < 1) or soften (T > 1) a set of log-probabilities."""
    scaled = np.asarray(log_probabilities, dtype=float) / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probabilities = np.exp(scaled)
    return probabilities / probabilities.sum(axis=1, keepdims=True)

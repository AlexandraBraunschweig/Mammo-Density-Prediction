"""Breast density grading from screening mammograms.

The package splits along a deliberate line: everything in :mod:`mammo.metadata`,
:mod:`mammo.metrics` and :mod:`mammo.plotting` is pure pandas/numpy, so the whole
analysis layer runs without torch installed. Only training and inference pull in the
deep-learning stack.
"""

from .config import (
    CLASS_COLUMNS,
    DENSITY_CLASSES,
    DENSITY_LONG,
    DENSITY_TO_INT,
    IMAGE_SIZE,
    INT_TO_DENSITY,
    NUM_CLASSES,
    TrainConfig,
)
from .metadata import (
    load_meta,
    load_predictions,
    load_test_meta,
    pool_posteriors,
    probabilities_of,
    to_breast_level,
    to_study_level,
)
from .metrics import (
    balanced_accuracy,
    bootstrap_ci,
    confusion_matrix,
    decode_expected,
    expected_calibration_error,
    macro_auc,
    odds_ratio_ci,
    ordinal_metrics,
    quadratic_weighted_kappa,
    wilson_interval,
)

__version__ = "0.2.0"

__all__ = [
    "CLASS_COLUMNS",
    "DENSITY_CLASSES",
    "DENSITY_LONG",
    "DENSITY_TO_INT",
    "INT_TO_DENSITY",
    "IMAGE_SIZE",
    "NUM_CLASSES",
    "TrainConfig",
    "balanced_accuracy",
    "bootstrap_ci",
    "confusion_matrix",
    "decode_expected",
    "expected_calibration_error",
    "load_meta",
    "load_predictions",
    "load_test_meta",
    "macro_auc",
    "odds_ratio_ci",
    "ordinal_metrics",
    "pool_posteriors",
    "probabilities_of",
    "quadratic_weighted_kappa",
    "to_breast_level",
    "to_study_level",
    "wilson_interval",
    "__version__",
]

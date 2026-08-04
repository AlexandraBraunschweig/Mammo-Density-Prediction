"""Unit-of-observation helpers and posterior pooling."""

import numpy as np
import pandas as pd
import pytest

from mammo.config import CLASS_COLUMNS
from mammo.metadata import (
    pool_posteriors,
    probabilities_of,
    to_breast_level,
    to_study_level,
)


@pytest.fixture
def exam() -> pd.DataFrame:
    """One exam: two breasts, two views each, all sharing a density grade of C."""
    rows = []
    for laterality in ("L", "R"):
        for view in ("CC", "MLO"):
            rows.append(
                {
                    "study_id": 1,
                    "image_id": len(rows) + 100,
                    "laterality": laterality,
                    "view": view,
                    "density": "C",
                    "target": 2,
                    "cancer": 1 if laterality == "L" else 0,
                    "class_0": 0.1,
                    "class_1": 0.2,
                    "class_2": 0.6,
                    "class_3": 0.1,
                }
            )
    return pd.DataFrame(rows)


def test_breast_level_collapses_views(exam):
    breasts = to_breast_level(exam)
    assert len(breasts) == 2
    assert set(breasts["laterality"]) == {"L", "R"}


def test_breast_level_preserves_the_per_breast_cancer_label(exam):
    breasts = to_breast_level(exam).set_index("laterality")
    assert breasts.loc["L", "cancer"] == 1
    assert breasts.loc["R", "cancer"] == 0


def test_study_level_collapses_the_whole_exam(exam):
    assert len(to_study_level(exam)) == 1


def test_pooling_averages_the_posteriors(exam):
    pooled = pool_posteriors(exam, ["study_id"], how="mean")
    assert len(pooled) == 1
    assert pooled["n_images"].iloc[0] == 4
    assert pooled[CLASS_COLUMNS].to_numpy().sum() == pytest.approx(1.0)
    assert pooled["pred"].iloc[0] == 2


def test_pooling_renormalises_every_method(exam):
    for how in ("mean", "median", "geometric mean", "most confident view"):
        pooled = pool_posteriors(exam, ["study_id", "laterality"], how=how)
        assert np.allclose(pooled[CLASS_COLUMNS].to_numpy().sum(axis=1), 1.0)


def test_pooling_can_flip_a_split_decision():
    """Two views disagreeing at the ends should pool to the middle grade."""
    frame = pd.DataFrame(
        [
            {"study_id": 1, "target": 2, "class_0": 0.6, "class_1": 0.2,
             "class_2": 0.1, "class_3": 0.1},
            {"study_id": 1, "target": 2, "class_0": 0.0, "class_1": 0.1,
             "class_2": 0.3, "class_3": 0.6},
        ]
    )
    assert list(frame[CLASS_COLUMNS].to_numpy().argmax(axis=1)) == [0, 3]
    assert pool_posteriors(frame, ["study_id"], how="mean")["pred"].iloc[0] == 3


def test_probabilities_of_returns_the_class_columns_in_order(exam):
    values = probabilities_of(exam)
    assert values.shape == (4, 4)
    assert values[0].tolist() == [0.1, 0.2, 0.6, 0.1]

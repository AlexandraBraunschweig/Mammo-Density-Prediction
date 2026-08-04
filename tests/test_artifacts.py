"""Integrity checks on the committed result files.

These guard against a silently corrupted or half-written prediction file: the analyses
downstream would still produce figures, they would just be wrong.
"""

import numpy as np
import pandas as pd
import pytest

from mammo.config import CLASS_COLUMNS, NUM_CLASSES, PRED_CSV, PROJECTIONS_CSV

pytestmark = pytest.mark.skipif(
    not PRED_CSV.exists(), reason="predictions.csv not present in this checkout"
)


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    return pd.read_csv(PRED_CSV)


def test_posteriors_are_normalised(predictions):
    totals = predictions[CLASS_COLUMNS].to_numpy().sum(axis=1)
    assert np.allclose(totals, 1.0, atol=1e-4)


def test_posteriors_are_probabilities(predictions):
    values = predictions[CLASS_COLUMNS].to_numpy()
    assert values.min() >= 0.0
    assert values.max() <= 1.0


def test_targets_are_valid_grades(predictions):
    assert set(predictions["target"].unique()) <= set(range(NUM_CLASSES))


def test_every_image_appears_once(predictions):
    assert predictions["image_id"].is_unique


def test_projections_cover_exactly_the_predicted_images(predictions):
    if not PROJECTIONS_CSV.exists():
        pytest.skip("pca_and_tsne.csv not present")
    projections = pd.read_csv(PROJECTIONS_CSV)
    assert set(projections["image_id"]) == set(predictions["image_id"])


def test_density_grade_is_constant_within_an_exam():
    """The analyses pool the images of an exam; that is only valid if the label is shared."""
    if not PROJECTIONS_CSV.exists():
        pytest.skip("pca_and_tsne.csv not present")
    projections = pd.read_csv(PROJECTIONS_CSV)
    per_study = projections.groupby("study_id")["density"].nunique()
    assert (per_study == 1).all()

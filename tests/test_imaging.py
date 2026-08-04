"""Breast segmentation and the handcrafted intensity features."""

import numpy as np
import pytest

from mammo.config import INTENSITY_SCALE
from mammo.imaging import FEATURE_NAMES, breast_mask, intensity_features, segment


def synthetic_mammogram(marker: bool = True, texture: bool = True) -> np.ndarray:
    """A bright textured blob on a dark field, optionally with a corner marker."""
    rng = np.random.default_rng(0)
    image = np.zeros((128, 96), dtype=np.float32)
    image[30:100, 10:70] = 30000.0
    if texture:
        image[30:100, 10:70] += rng.normal(0, 500, size=(70, 60)).astype(np.float32)
    if marker:
        image[2:8, 86:94] = 60000.0  # laterality marker, disconnected from the breast
    return image


def test_features_stay_finite_on_a_perfectly_flat_breast():
    """Zero variance makes the shape moments undefined; they must not leak NaN."""
    features = intensity_features(synthetic_mammogram(marker=False, texture=False))
    assert np.isfinite(features["skew_intensity"])
    assert np.isfinite(features["kurtosis_intensity"])


def test_mask_selects_the_breast_not_the_marker():
    mask = breast_mask(synthetic_mammogram())
    assert mask[60, 40], "the breast body must be inside the mask"
    assert not mask[4, 90], "the burnt-in marker must be excluded"


def test_mask_area_matches_the_drawn_region():
    mask = breast_mask(synthetic_mammogram())
    assert mask.sum() == pytest.approx(70 * 60, rel=0.02)


def test_segment_zeroes_everything_outside_the_mask():
    segmented = segment(synthetic_mammogram())
    assert segmented[4, 90] == 0.0
    assert segmented[60, 40] > 0.0


def test_segment_does_not_mutate_its_input():
    image = synthetic_mammogram()
    before = image.copy()
    segment(image)
    assert np.array_equal(image, before)


def test_mask_handles_an_empty_image():
    assert breast_mask(np.zeros((32, 32), dtype=np.float32)).sum() == 0


def test_features_are_complete_and_finite():
    features = intensity_features(synthetic_mammogram())
    assert set(features) == set(FEATURE_NAMES)
    assert all(np.isfinite(v) for v in features.values())


def test_features_are_nan_when_there_is_no_breast():
    features = intensity_features(np.zeros((32, 32), dtype=np.float32))
    assert all(np.isnan(v) for v in features.values())


def test_percent_density_rises_with_more_bright_tissue():
    sparse = synthetic_mammogram(marker=False)
    dense = sparse.copy()
    dense[40:90, 20:60] = 60000.0  # a bright fibroglandular core

    sparse_pd = intensity_features(sparse)["percent_density_mean_plus_half_sd"]
    dense_pd = intensity_features(dense)["percent_density_mean_plus_half_sd"]
    assert dense_pd > sparse_pd


def test_intensity_features_are_scaled_to_unit_range():
    features = intensity_features(synthetic_mammogram())
    assert 0.0 <= features["mean_intensity"] <= 1.0
    assert features["mean_intensity"] == pytest.approx(30000.0 / INTENSITY_SCALE, rel=0.01)

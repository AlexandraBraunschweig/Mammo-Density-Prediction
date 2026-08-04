"""Reading mammograms and separating breast tissue from everything else.

Raw screening images carry a lot that is not breast: the black air gap, the laterality
marker burnt into a corner, occasionally a bright collimation edge. Keeping the largest
bright connected component drops all of it and leaves a clean field for both the network
and the intensity statistics in the analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import IMAGE_DIR, INTENSITY_SCALE

#: Pixels below this value (on an 8-bit rescale) are treated as background.
BACKGROUND_THRESHOLD = 5


def image_path(study_id, image_id) -> Path:
    return IMAGE_DIR / str(study_id) / f"{image_id}.png"


def load_image(study_id, image_id) -> np.ndarray:
    """Load one 16-bit mammogram as float32, unscaled."""
    from skimage.io import imread

    return imread(image_path(study_id, image_id)).astype(np.float32)


def breast_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of the breast: the largest bright connected component."""
    import cv2
    from skimage.util import img_as_ubyte

    normalised = image - image.min()
    peak = normalised.max()
    if peak == 0:
        return np.zeros_like(image, dtype=bool)
    normalised = normalised / peak

    binary = cv2.threshold(
        img_as_ubyte(normalised), BACKGROUND_THRESHOLD, 255, cv2.THRESH_BINARY
    )[1]
    count, labelled, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    if count <= 1:
        return np.ones_like(image, dtype=bool)

    largest, _ = max(
        ((i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)), key=lambda x: x[1]
    )
    return labelled == largest


def segment(image: np.ndarray) -> np.ndarray:
    """Zero everything outside the breast. Operates on a copy."""
    out = image.copy()
    out[~breast_mask(image)] = 0
    return out


def to_model_input(image: np.ndarray):
    """Segment, scale to [0, 1] and stack to three channels: one 1x3xHxW batch.

    This is exactly what the validation and test dataloaders feed the network, so a
    single-image prediction made through here matches a batched one.
    """
    import torch

    scaled = segment(image) / INTENSITY_SCALE
    tensor = torch.from_numpy(scaled).float().unsqueeze(0)
    return tensor.repeat(3, 1, 1).unsqueeze(0)


def intensity_features(image: np.ndarray) -> dict[str, float]:
    """Fourteen intensity statistics computed inside the breast.

    This is the pre-deep-learning way to quantify density: segment the breast, describe
    its histogram, and in particular count the fraction of bright (fibroglandular) pixels.
    """
    from scipy import stats as scipy_stats
    from skimage.filters import threshold_otsu

    mask = breast_mask(image)
    pixels = image[mask]
    names = FEATURE_NAMES
    if pixels.size < 50:
        return dict.fromkeys(names, float("nan"))

    pixels = pixels / INTENSITY_SCALE
    p10, p25, p50, p75, p90 = np.percentile(pixels, [10, 25, 50, 75, 90])
    try:
        otsu = float(threshold_otsu(pixels))
    except ValueError:
        otsu = float(pixels.mean())

    # A region of constant intensity has undefined shape moments. That never happens on a
    # real mammogram, but a NaN here would silently drop the whole image from the model
    # that consumes these features, so report the degenerate value instead.
    spread = float(pixels.std())
    skew = float(scipy_stats.skew(pixels)) if spread > 0 else 0.0
    kurtosis = float(scipy_stats.kurtosis(pixels)) if spread > 0 else 0.0

    values = [
        float(mask.mean()),
        float(pixels.mean()),
        spread,
        skew,
        kurtosis,
        float(p10),
        float(p25),
        float(p50),
        float(p75),
        float(p90),
        float(p90 - p10),
        float((pixels > otsu).mean()),
        float((pixels > pixels.mean() + 0.5 * pixels.std()).mean()),
        otsu,
    ]
    return dict(zip(names, values))


FEATURE_NAMES = [
    "breast_area_fraction",
    "mean_intensity",
    "std_intensity",
    "skew_intensity",
    "kurtosis_intensity",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "contrast_p90_p10",
    "percent_density_otsu",
    "percent_density_mean_plus_half_sd",
    "otsu_threshold",
]

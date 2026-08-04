"""Paths, task constants and the training configuration.

Every path is derived from the repository root, which can be overridden with the
``MAMMO_ROOT`` environment variable so the package works from an editable install, a
site-packages install, or a container mount.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------

ROOT = Path(os.environ.get("MAMMO_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = ROOT / "data" / "rsna-small"
IMAGE_DIR = DATA_DIR / "images"
META_CSV = DATA_DIR / "meta.csv"

OUTPUT_DIR = ROOT / "output"
RUN_DIR = OUTPUT_DIR / "mammo-net"
PRED_CSV = RUN_DIR / "predictions.csv"
EMBEDDINGS_CSV = RUN_DIR / "embeddings.csv"
PROJECTIONS_CSV = RUN_DIR / "pca_and_tsne.csv"
PIXEL_FEATURES_CSV = RUN_DIR / "pixel_features.csv"
CHECKPOINT = OUTPUT_DIR / "best_mammo_model.ckpt"

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
METRICS_JSON = RESULTS_DIR / "metrics.json"

# --------------------------------------------------------------------------------------
# Task constants
# --------------------------------------------------------------------------------------

#: BI-RADS breast density categories, in clinical order (least to most dense).
DENSITY_CLASSES = ["A", "B", "C", "D"]
DENSITY_TO_INT = {name: index for index, name in enumerate(DENSITY_CLASSES)}
INT_TO_DENSITY = {index: name for name, index in DENSITY_TO_INT.items()}
NUM_CLASSES = len(DENSITY_CLASSES)
CLASS_COLUMNS = [f"class_{i}" for i in range(NUM_CLASSES)]

DENSITY_LONG = {
    "A": "A · almost entirely fatty",
    "B": "B · scattered fibroglandular",
    "C": "C · heterogeneously dense",
    "D": "D · extremely dense",
}

#: Height, width of the preprocessed images on disk.
IMAGE_SIZE = (128, 96)

#: 16-bit mammograms are scaled by this constant rather than per-image, so that absolute
#: brightness stays comparable between images.
INTENSITY_SCALE = 65535.0

SUPPORTED_BACKBONES = (
    "resnet18",
    "resnet34",
    "resnet50",
    "densenet121",
    "densenet201",
    "efficientnet_b0",
    "efficientnet_b2",
    "efficientnet_b3",
    "mobilenet_v3_small",
)


@dataclass
class TrainConfig:
    """Everything that defines a training run."""

    backbone: str = "resnet50"
    max_epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 5e-5
    num_workers: int = 4
    label_smoothing: float = 0.1
    dropout: float = 0.4
    freeze_backbone: bool = False
    early_stopping_patience: int = 10
    lr_step_size: int = 10
    lr_gamma: float = 0.5
    seed: int = 42
    cache_gib: float = 0.0
    image_size: tuple[int, int] = field(default_factory=lambda: IMAGE_SIZE)

    def as_dict(self) -> dict:
        return asdict(self)


def ensure_dirs() -> None:
    """Create the output directories a run writes into."""
    for path in (RUN_DIR, FIG_DIR, TABLE_DIR):
        path.mkdir(parents=True, exist_ok=True)

"""Loading the tabular side of the dataset, at the right unit of observation.

The metadata is recorded at three different granularities, and using the wrong one
inflates the sample size by up to four times:

===================================  =====================================
density, age, implant, machine_id    one value per exam (``study_id``)
cancer                               one value per breast (exam x side)
pixels                               one value per image
===================================  =====================================

Nothing here imports torch, so the whole analysis layer runs on a machine with only
pandas and scikit-learn installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CLASS_COLUMNS,
    DENSITY_TO_INT,
    META_CSV,
    PRED_CSV,
    PROJECTIONS_CSV,
)
from .metrics import entropy, expected_class

META_COLUMNS = [
    "image_id",
    "study_id",
    "laterality",
    "view",
    "age",
    "cancer",
    "implant",
    "density",
    "machine_id",
    "split",
]

AGE_BINS = [0, 45, 55, 65, 75, 200]
AGE_LABELS = ["<45", "45-54", "55-64", "65-74", "75+"]


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise SystemExit(
            f"\nMissing required input: {path}\n{hint}\n"
            "See the 'Running it' section of the README.\n"
        )
    return path


def _derive_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["label"] = df["density"].map(DENSITY_TO_INT)
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    return df


def load_meta() -> pd.DataFrame:
    """Metadata for every image in the cohort. Requires the downloaded dataset."""
    require(META_CSV, "Download and unzip the dataset into ./data (see README).")
    return _derive_columns(pd.read_csv(META_CSV))


def load_test_meta() -> pd.DataFrame:
    """Metadata for the test images only.

    Prefers the full ``meta.csv`` but falls back to the committed projections file, which
    already carries every metadata column for exactly the test rows. That fallback is what
    lets the evaluation analyses run on a fresh clone with no dataset download.
    """
    if META_CSV.exists():
        return load_meta()
    require(
        PROJECTIONS_CSV,
        "Need either data/rsna-small/meta.csv or output/mammo-net/pca_and_tsne.csv.",
    )
    return _derive_columns(pd.read_csv(PROJECTIONS_CSV)[META_COLUMNS].copy())


def load_predictions(with_meta: bool = True) -> pd.DataFrame:
    """Test-set posteriors, with the derived columns every analysis wants."""
    require(PRED_CSV, "Run `mammo predict` to produce predictions.csv.")
    df = pd.read_csv(PRED_CSV)

    probabilities = df[CLASS_COLUMNS].to_numpy()
    df["pred"] = probabilities.argmax(axis=1)
    df["confidence"] = probabilities.max(axis=1)
    df["entropy"] = entropy(probabilities)
    df["expected_class"] = expected_class(probabilities)
    df["correct"] = df["pred"] == df["target"]

    if with_meta:
        meta = load_test_meta()
        before = len(df)
        df = df.merge(
            meta.drop(columns=["label"]), on=["image_id", "study_id"], how="inner"
        )
        if len(df) != before:
            raise SystemExit(f"predictions/metadata join lost rows ({before} -> {len(df)})")
    return df


def probabilities_of(df: pd.DataFrame) -> np.ndarray:
    return df[CLASS_COLUMNS].to_numpy()


def to_breast_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per breast - the unit at which cancer is recorded."""
    return (
        df.sort_values(["study_id", "laterality", "view"])
        .groupby(["study_id", "laterality"], as_index=False)
        .first()
    )


def to_study_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per exam - the unit at which density is recorded."""
    return (
        df.sort_values(["study_id", "laterality", "view"])
        .groupby("study_id", as_index=False)
        .first()
    )


def pool_posteriors(df: pd.DataFrame, keys: list[str], how: str = "mean") -> pd.DataFrame:
    """Combine the per-image posteriors of a breast or an exam into one prediction."""
    poolers = {
        "mean": lambda p: p.mean(axis=0),
        "median": lambda p: np.median(p, axis=0),
        "geometric mean": lambda p: np.exp(np.log(np.clip(p, 1e-12, None)).mean(axis=0)),
        "most confident view": lambda p: p[p.max(axis=1).argmax()],
    }
    pool = poolers[how]

    rows = []
    for key, group in df.groupby(keys):
        pooled = pool(probabilities_of(group))
        pooled = pooled / pooled.sum()
        rows.append(
            {
                "key": key,
                "target": int(group["target"].iloc[0]),
                "n_images": len(group),
                **{column: pooled[i] for i, column in enumerate(CLASS_COLUMNS)},
            }
        )

    out = pd.DataFrame(rows)
    out["pred"] = out[CLASS_COLUMNS].to_numpy().argmax(axis=1)
    return out


POOLING_METHODS = ["mean", "median", "geometric mean", "most confident view"]

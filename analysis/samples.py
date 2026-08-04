"""What the four BI-RADS classes actually look like, and what the model is fed.

Two figures: a montage of random examples per class next to the pixel-wise mean of
every image in that class, and a walk-through of the preprocessing that turns a raw
16-bit mammogram into a model input.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mammo.config import (
    DENSITY_CLASSES,
    DENSITY_LONG,
    IMAGE_DIR,
)
from mammo.imaging import (
    breast_mask,
    load_image,
)
from mammo.metadata import (
    load_meta,
    require,
)
from mammo.plotting import (
    INK,
    INK_SECONDARY,
    header,
    save_fig,
    setup_style,
    titled,
)

N_EXAMPLES = 5
SEED = 7


def class_montage(meta: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(
        len(DENSITY_CLASSES),
        N_EXAMPLES + 1,
        figsize=(1.35 * (N_EXAMPLES + 1) + 1.0, 1.95 * len(DENSITY_CLASSES)),
        gridspec_kw={"wspace": 0.04, "hspace": 0.06},
    )

    for row, cls in enumerate(DENSITY_CLASSES):
        subset = meta[(meta["density"] == cls) & (meta["view"] == "MLO")]
        picks = subset.iloc[rng.choice(len(subset), size=N_EXAMPLES, replace=False)]

        for col, record in enumerate(picks.itertuples()):
            ax = axes[row, col]
            ax.imshow(load_image(record.study_id, record.image_id), cmap="gray")
            ax.axis("off")
            if col == 0:
                ax.text(
                    -0.12,
                    0.5,
                    DENSITY_LONG[cls],
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=INK,
                )

        # Pixel-wise mean over the whole class: the population-level gradient.
        stack = np.zeros((128, 96), dtype=np.float64)
        sample = subset.iloc[rng.choice(len(subset), size=min(400, len(subset)), replace=False)]
        for record in sample.itertuples():
            image = load_image(record.study_id, record.image_id)
            if image.shape == stack.shape:
                stack += image / 65535.0
        ax = axes[row, N_EXAMPLES]
        ax.imshow(stack / len(sample), cmap="gray")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(True)
        if row == 0:
            ax.set_title(f"mean of\n{len(sample)} images", fontsize=9, color=INK_SECONDARY,
                         loc="center", fontweight="normal", pad=6)

    fig.suptitle(
        "Four grades of breast density (MLO view)",
        x=0.09,
        y=0.995,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.09,
        0.955,
        "random examples per class, and the class average on the right - the bright "
        "fibroglandular region grows from A to D",
        ha="left",
        fontsize=9,
        color=INK_SECONDARY,
    )
    fig.subplots_adjust(top=0.90, left=0.09, right=0.99, bottom=0.01)
    save_fig(fig, "density_classes")


def preprocessing_walkthrough(meta: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    record = meta[meta["density"] == "C"].iloc[rng.integers(0, 100)]
    raw = load_image(record.study_id, record.image_id)
    mask = breast_mask(raw)
    masked = raw.copy()
    masked[~mask] = 0

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6))
    panels = [
        (raw, "gray", "1 · raw 16-bit PNG", f"{raw.shape[1]}x{raw.shape[0]} px, values 0-65,535"),
        (mask, "gray", "2 · breast mask", "largest bright connected component"),
        (masked, "gray", "3 · background removed", "labels, markers and skin folds dropped"),
        (masked / 65535.0, "gray", "4 · model input", "scaled to [0,1], copied to 3 channels"),
    ]
    for ax, (image, cmap, title, subtitle) in zip(axes, panels):
        ax.imshow(image, cmap=cmap)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        titled(ax, title, subtitle)
    fig.tight_layout()
    save_fig(fig, "preprocessing")


def main() -> None:
    setup_style()
    header("Example images and preprocessing")
    require(IMAGE_DIR, "The image folder is needed for this figure (see README).")
    meta = load_meta()
    class_montage(meta)
    preprocessing_walkthrough(meta)


if __name__ == "__main__":
    main()

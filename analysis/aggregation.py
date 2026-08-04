"""Screening exams are not single images - so stop scoring the model as if they were.

`01_dataset_eda.py` established that the density grade is recorded once per exam and
copied onto all four images. Two consequences:

1. A radiologist reports one grade per exam, so the exam - not the image - is the unit
   the model should be judged on. Averaging the views is free accuracy.
2. Because the four images share a label, any disagreement between them is pure model
   noise. That gives a test-retest reliability measure that needs no extra annotation.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mammo.config import (
    CLASS_COLUMNS,
    DENSITY_CLASSES,
    NUM_CLASSES,
)
from mammo.metadata import (
    load_predictions,
    probabilities_of,
)
from mammo.metrics import (
    balanced_accuracy,
    macro_auc,
    ordinal_metrics,
)
from mammo.plotting import (
    CATEGORICAL,
    INK,
    INK_SECONDARY,
    SURFACE,
    header,
    save_fig,
    save_table,
    setup_style,
    titled,
    update_metrics,
)

AGGREGATORS = {
    "mean": lambda p: p.mean(axis=0),
    "median": lambda p: np.median(p, axis=0),
    "geometric mean": lambda p: np.exp(np.log(np.clip(p, 1e-12, None)).mean(axis=0)),
    "most confident view": lambda p: p[p.max(axis=1).argmax()],
}


def aggregate(df: pd.DataFrame, keys: list[str], how: str) -> pd.DataFrame:
    """Pool the per-image posteriors of a breast or an exam into one prediction."""
    fn = AGGREGATORS[how]
    rows = []
    for key, group in df.groupby(keys):
        pooled = fn(probabilities_of(group))
        pooled = pooled / pooled.sum()
        rows.append(
            {
                "key": key,
                "target": int(group["target"].iloc[0]),
                "n_images": len(group),
                **{c: pooled[i] for i, c in enumerate(CLASS_COLUMNS)},
            }
        )
    out = pd.DataFrame(rows)
    out["pred"] = out[CLASS_COLUMNS].to_numpy().argmax(axis=1)
    return out


def level_table(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy at image, breast and exam level, for each pooling rule."""
    rows = []

    base = ordinal_metrics(df["target"], df["pred"])
    rows.append(
        {
            "level": "image",
            "pooling": "-",
            "units": len(df),
            **base,
            "balanced_accuracy": balanced_accuracy(df["target"], df["pred"]),
            "macro_auc": macro_auc(df["target"].to_numpy(), probabilities_of(df)),
        }
    )

    for level, keys in [("breast", ["study_id", "laterality"]), ("exam", ["study_id"])]:
        for how in AGGREGATORS:
            pooled = aggregate(df, keys, how)
            m = ordinal_metrics(pooled["target"], pooled["pred"])
            rows.append(
                {
                    "level": level,
                    "pooling": how,
                    "units": len(pooled),
                    **m,
                    "balanced_accuracy": balanced_accuracy(pooled["target"], pooled["pred"]),
                    "macro_auc": macro_auc(pooled["target"].to_numpy(), probabilities_of(pooled)),
                }
            )

    out = pd.DataFrame(rows).drop(columns=["n"])
    numeric = out.select_dtypes(include=[float]).columns
    out[numeric] = out[numeric].round(4)
    return out


def consistency(df: pd.DataFrame) -> dict:
    """How often does the model contradict itself on images that share a ground truth?"""
    results = {}

    # --- the two views of one breast ------------------------------------------------
    pairs = []
    for _, group in df.groupby(["study_id", "laterality"]):
        cc = group[group["view"] == "CC"]
        mlo = group[group["view"] == "MLO"]
        if len(cc) == 1 and len(mlo) == 1:
            pairs.append((int(cc["pred"].iloc[0]), int(mlo["pred"].iloc[0])))
    view_pairs = np.array(pairs)

    # --- the two breasts of one woman -----------------------------------------------
    lat_pairs = []
    for _, group in df.groupby("study_id"):
        left = group[group["laterality"] == "L"]
        right = group[group["laterality"] == "R"]
        if len(left) and len(right):
            lat_pairs.append(
                (
                    int(np.round(left["expected_class"].mean())),
                    int(np.round(right["expected_class"].mean())),
                )
            )
    lat_pairs = np.array(lat_pairs)

    for name, arr in [("cc_vs_mlo", view_pairs), ("left_vs_right", lat_pairs)]:
        agree = float((arr[:, 0] == arr[:, 1]).mean())
        within_one = float((np.abs(arr[:, 0] - arr[:, 1]) <= 1).mean())
        results[f"{name}_agreement_%"] = round(100 * agree, 2)
        results[f"{name}_within_one_%"] = round(100 * within_one, 2)
        results[f"{name}_n"] = int(len(arr))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for ax, arr, title, subtitle in [
        (
            axes[0],
            view_pairs,
            "The same breast, two views",
            f"{results['cc_vs_mlo_agreement_%']:.0f}% of {len(view_pairs):,} breasts get the "
            "same grade from CC and MLO",
        ),
        (
            axes[1],
            lat_pairs,
            "The same woman, two breasts",
            f"{results['left_vs_right_agreement_%']:.0f}% of {len(lat_pairs):,} exams get the "
            "same grade left and right",
        ),
    ]:
        matrix = np.zeros((NUM_CLASSES, NUM_CLASSES))
        for a, b in arr:
            matrix[a, b] += 1
        matrix = 100 * matrix / matrix.sum()
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                if matrix[i, j] >= 0.05:
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=SURFACE if matrix[i, j] > 0.55 * matrix.max() else INK,
                    )
        ax.set_xticks(range(NUM_CLASSES), DENSITY_CLASSES)
        ax.set_yticks(range(NUM_CLASSES), DENSITY_CLASSES)
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        titled(ax, title, subtitle)
    axes[0].set_xlabel("predicted from MLO")
    axes[0].set_ylabel("predicted from CC")
    axes[1].set_xlabel("predicted for the right breast")
    axes[1].set_ylabel("predicted for the left breast")
    fig.text(
        0.5,
        -0.04,
        "Ground truth is identical within every cell of both panels, so everything "
        "off-diagonal is the model disagreeing with itself (% of pairs).",
        ha="center",
        fontsize=9,
        color=INK_SECONDARY,
    )
    fig.tight_layout()
    save_fig(fig, "self_consistency")
    return results


def plot_levels(table: pd.DataFrame) -> None:
    best = (
        table[table["pooling"].isin(["-", "mean"])]
        .set_index("level")
        .loc[["image", "breast", "exam"]]
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(best))
    width = 0.36
    for i, (col, label) in enumerate(
        [("accuracy", "exact-grade accuracy"), ("quadratic_weighted_kappa", "quadratic kappa")]
    ):
        bars = ax.bar(
            x + (i - 0.5) * width,
            100 * best[col],
            width=width * 0.92,
            color=CATEGORICAL[i],
            label=label,
            linewidth=0,
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=9, color=INK, padding=3)
    ax.set_xticks(
        x, [f"{lvl}\n(n={int(best.loc[lvl, 'units']):,})" for lvl in best.index]
    )
    ax.set_ylabel("score (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    gain = 100 * (best.loc["exam", "accuracy"] - best.loc["image", "accuracy"])
    titled(
        ax,
        "Pooling the views of an exam is free accuracy",
        f"averaging the posteriors of one exam adds {gain:+.1f} points over "
        "single-image scoring - no retraining",
    )
    fig.tight_layout()
    save_fig(fig, "aggregation_levels")


def main() -> None:
    setup_style()
    header("From images to exams")
    df = load_predictions()

    table = level_table(df)
    save_table(table, "aggregation_levels")
    print(table.to_string(index=False))

    plot_levels(table)
    cons = consistency(df)
    for k, v in cons.items():
        print(f"  {k}: {v}")

    image_row = table[table["level"] == "image"].iloc[0]
    exam_row = table[(table["level"] == "exam") & (table["pooling"] == "mean")].iloc[0]
    update_metrics(
        "aggregation",
        {
            "image_accuracy": float(image_row["accuracy"]),
            "image_qwk": float(image_row["quadratic_weighted_kappa"]),
            "exam_accuracy": float(exam_row["accuracy"]),
            "exam_qwk": float(exam_row["quadratic_weighted_kappa"]),
            "exam_macro_auc": float(exam_row["macro_auc"]),
            "accuracy_gain_points": round(
                100 * float(exam_row["accuracy"] - image_row["accuracy"]), 2
            ),
            **cons,
        },
    )


if __name__ == "__main__":
    main()

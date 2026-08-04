"""How much of the CNN's score is just "bright pixels take up a lot of the breast"?

Before deep learning, breast density was quantified by thresholding: segment the breast,
count the pixels brighter than a cut-off, divide. That is the whole idea behind percent
density measures such as Cumulus. This script rebuilds that idea in fourteen numbers per
image, fits a gradient-boosted tree on them, and puts it next to the fine-tuned
ResNet-50 on exactly the same test images.

The comparison is the point. A CNN that only matches thresholding would not be worth its
compute; a CNN that beats it tells you how much of the grade lives in texture and
structure rather than in the intensity histogram.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight

from mammo.config import (
    DENSITY_CLASSES,
    IMAGE_DIR,
    PIXEL_FEATURES_CSV,
)
from mammo.imaging import (
    FEATURE_NAMES,
    intensity_features,
    load_image,
)
from mammo.metadata import (
    load_meta,
    load_predictions,
    require,
)
from mammo.metrics import (
    balanced_accuracy,
    macro_auc,
    ordinal_metrics,
)
from mammo.plotting import (
    CATEGORICAL,
    DENSITY_COLORS,
    INK,
    INK_SECONDARY,
    NEUTRAL,
    SURFACE,
    header,
    save_fig,
    save_table,
    setup_style,
    titled,
    update_metrics,
)

FEATURE_CACHE = PIXEL_FEATURES_CSV


def build_feature_table(meta: pd.DataFrame) -> pd.DataFrame:
    if FEATURE_CACHE.exists():
        cached = pd.read_csv(FEATURE_CACHE)
        if len(cached) == len(meta):
            print(f"  reusing cached features ({FEATURE_CACHE.name})")
            return cached

    require(IMAGE_DIR, "The images are needed for the pixel baseline (see README).")
    print(f"  extracting features from {len(meta):,} images ...")
    start = time.time()
    rows = []
    for i, record in enumerate(meta.itertuples(), 1):
        rows.append(intensity_features(load_image(record.study_id, record.image_id)))
        if i % 5000 == 0:
            print(f"    {i:,}/{len(meta):,}  ({time.time() - start:.0f}s)")
    table = pd.DataFrame(rows, columns=FEATURE_NAMES)
    table.insert(0, "image_id", meta["image_id"].to_numpy())
    FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(FEATURE_CACHE, index=False)
    print(f"  cached -> {FEATURE_CACHE.name} ({time.time() - start:.0f}s)")
    return table


def fit_baseline(data: pd.DataFrame):
    train = data[data["split"] == "training"]
    test = data[data["split"] == "test"]

    X_train = train[FEATURE_NAMES].to_numpy()
    y_train = train["label"].to_numpy()
    X_test = test[FEATURE_NAMES].to_numpy()
    y_test = test["label"].to_numpy()

    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=0,
    )
    # Mirror the CNN's balanced sampler so the two models face the same class prior.
    model.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))

    probs = model.predict_proba(X_test)
    pred = probs.argmax(axis=1)
    metrics = ordinal_metrics(y_test, pred)
    metrics["balanced_accuracy"] = balanced_accuracy(y_test, pred)
    metrics["macro_auc"] = macro_auc(y_test, probs)
    return model, test, pred, metrics


def plot_comparison(data: pd.DataFrame, baseline: dict, cnn: dict, importance) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # --- the most informative single statistic ----------------------------------------
    ax = axes[0]
    correlations = {
        name: stats.spearmanr(data["label"], data[name], nan_policy="omit")[0]
        for name in FEATURE_NAMES
    }
    best = max(correlations, key=lambda k: abs(correlations[k]))
    otsu_rho = correlations["percent_density_otsu"]
    groups = [data.loc[data["density"] == c, best].dropna() for c in DENSITY_CLASSES]
    parts = ax.boxplot(
        groups,
        patch_artist=True,
        widths=0.55,
        medianprops=dict(color=INK, linewidth=1.6),
        flierprops=dict(marker=".", markersize=2, markerfacecolor=NEUTRAL,
                        markeredgecolor="none", alpha=0.25),
        whiskerprops=dict(color=NEUTRAL),
        capprops=dict(color=NEUTRAL),
    )
    for patch, colour in zip(parts["boxes"], DENSITY_COLORS):
        patch.set_facecolor(colour)
        patch.set_edgecolor(SURFACE)
        patch.set_linewidth(1.5)
    ax.set_xticks(range(1, 5), DENSITY_CLASSES)
    ax.set_xlabel("BI-RADS density class")
    ax.set_ylabel(best.replace("_", " ") + " (normalised intensity)")
    spread = np.concatenate([g.to_numpy() for g in groups])
    ax.set_ylim(*np.percentile(spread, [0.2, 99.5]))
    titled(
        ax,
        "Plain intensity statistics do carry the grade",
        f"strongest single feature: {best.replace('_', ' ')}, Spearman rho = "
        f"{correlations[best]:+.2f}",
    )
    ax.text(
        0.0,
        -0.30,
        f"The textbook percent-density feature, built on a per-image Otsu threshold, manages "
        f"only rho = {otsu_rho:+.2f}:\nan adaptive threshold re-centres every breast and "
        "cancels the very signal it is meant to measure.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=INK_SECONDARY,
        va="top",
    )

    # --- baseline vs CNN --------------------------------------------------------------
    ax = axes[1]
    keys = [
        ("accuracy", "accuracy"),
        ("balanced_accuracy", "balanced acc."),
        ("quadratic_weighted_kappa", "kappa"),
        ("macro_auc", "macro AUC"),
    ]
    y = np.arange(len(keys))[::-1]
    height = 0.38
    for i, (name, values, colour) in enumerate(
        [("ResNet-50", cnn, CATEGORICAL[0]), ("14 pixel features", baseline, CATEGORICAL[1])]
    ):
        bars = ax.barh(
            y + (0.5 - i) * height,
            [100 * values[k] for k, _ in keys],
            height=height * 0.9,
            color=colour,
            label=name,
            edgecolor=SURFACE,
            linewidth=1.2,
        )
        ax.bar_label(bars, fmt="%.0f", fontsize=8.5, color=INK, padding=3)
    ax.set_yticks(y, [label for _, label in keys])
    ax.set_xlabel("score (%)")
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    gap = 100 * (cnn["accuracy"] - baseline["accuracy"])
    titled(
        ax,
        f"Deep features are worth {gap:.0f} accuracy points",
        f"but fourteen numbers already reach {100 * baseline['macro_auc']:.0f} macro AUC - "
        "most of the easy signal is in the histogram",
    )

    # --- permutation importance -------------------------------------------------------
    ax = axes[2]
    order = np.argsort(importance.importances_mean)[-8:]
    ypos = np.arange(len(order))
    ax.barh(
        ypos,
        importance.importances_mean[order],
        xerr=importance.importances_std[order],
        color=CATEGORICAL[1],
        height=0.65,
        edgecolor=SURFACE,
        linewidth=1.2,
        error_kw=dict(ecolor=INK_SECONDARY, elinewidth=1),
    )
    ax.set_yticks(ypos, [FEATURE_NAMES[i].replace("_", " ") for i in order])
    ax.set_xlabel("drop in accuracy when shuffled")
    ax.grid(axis="y", visible=False)
    titled(
        ax,
        "What the baseline leans on",
        "permutation importance on the test set, 10 repeats",
    )

    fig.tight_layout()
    save_fig(fig, "pixel_baseline")


def main() -> None:
    setup_style()
    header("A pre-deep-learning baseline")

    meta = load_meta()
    features = build_feature_table(meta)
    data = meta.merge(features, on="image_id", how="inner")
    data = data.dropna(subset=FEATURE_NAMES)
    print(f"  usable images: {len(data):,}")

    model, test, pred, baseline = fit_baseline(data)
    print("  baseline: " + "  ".join(f"{k}={v:.4f}" for k, v in baseline.items() if k != "n"))

    cnn_df = load_predictions(with_meta=False)
    cnn = ordinal_metrics(cnn_df["target"], cnn_df["pred"])
    cnn["balanced_accuracy"] = balanced_accuracy(cnn_df["target"], cnn_df["pred"])
    cnn["macro_auc"] = macro_auc(
        cnn_df["target"].to_numpy(), cnn_df[[f"class_{i}" for i in range(4)]].to_numpy()
    )
    print("  cnn:      " + "  ".join(f"{k}={v:.4f}" for k, v in cnn.items() if k != "n"))

    importance = permutation_importance(
        model,
        test[FEATURE_NAMES].to_numpy(),
        test["label"].to_numpy(),
        n_repeats=10,
        random_state=0,
        n_jobs=-1,
    )

    plot_comparison(data, baseline, cnn, importance)

    comparison = pd.DataFrame(
        [
            {"model": "14 pixel features + gradient boosting", **baseline},
            {"model": "ResNet-50 fine-tuned", **cnn},
        ]
    ).round(4)
    save_table(comparison, "baseline_vs_cnn")
    print(comparison.to_string(index=False))

    ranked = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "importance_mean": importance.importances_mean.round(5),
            "importance_std": importance.importances_std.round(5),
        }
    ).sort_values("importance_mean", ascending=False)
    save_table(ranked, "pixel_feature_importance")

    rho, _ = stats.spearmanr(data["label"], data["percent_density_otsu"], nan_policy="omit")
    update_metrics(
        "pixel_baseline",
        {
            "n_features": len(FEATURE_NAMES),
            "baseline": {k: v for k, v in baseline.items()},
            "cnn": {k: v for k, v in cnn.items()},
            "accuracy_gap_points": round(100 * (cnn["accuracy"] - baseline["accuracy"]), 2),
            "qwk_gap": round(
                cnn["quadratic_weighted_kappa"] - baseline["quadratic_weighted_kappa"], 4
            ),
            "percent_density_spearman": round(float(rho), 4),
            "top_feature": ranked.iloc[0]["feature"],
        },
    )


if __name__ == "__main__":
    main()

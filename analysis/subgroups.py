"""Subgroup performance with uncertainty attached.

A per-subgroup ROC curve without a confidence interval invites over-reading: a
subgroup of 129 images will look different from the overall population whether or not
anything is actually wrong. Here every subgroup gets a bootstrap interval, so a gap only
counts when the intervals separate.

Balanced accuracy is the headline metric rather than quadratic kappa, because kappa is
a function of the label distribution inside the subgroup - subgroups with a narrow
class mix score lower for reasons that have nothing to do with model quality.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mammo.config import (
    DENSITY_CLASSES,
)
from mammo.metadata import (
    load_predictions,
    probabilities_of,
)
from mammo.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    macro_auc,
    ordinal_metrics,
)
from mammo.plotting import (
    CATEGORICAL,
    GRID,
    INK,
    INK_SECONDARY,
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    SURFACE,
    header,
    save_fig,
    save_table,
    setup_style,
    titled,
    update_metrics,
)

MIN_SUBGROUP = 100
N_BOOT = 1000


def subgroup_rows(df: pd.DataFrame) -> pd.DataFrame:
    attributes = {
        "view": df["view"],
        "laterality": df["laterality"],
        "age group": df["age_group"].astype(str),
        "implant": df["implant"].map({0: "no implant", 1: "implant"}),
        "cancer": df["cancer"].map({0: "no cancer", 1: "cancer"}),
        "scanner": df["machine_id"].map(lambda m: f"#{m}"),
    }

    rows = []
    for attribute, series in attributes.items():
        for value, index in series.groupby(series).groups.items():
            sub = df.loc[index]
            if len(sub) < MIN_SUBGROUP or str(value) in {"nan", "None"}:
                continue
            y = sub["target"].to_numpy()
            pred = sub["pred"].to_numpy()
            probs = probabilities_of(sub)

            lo, hi = bootstrap_ci(
                lambda idx, y=y, pred=pred: balanced_accuracy(y[idx], pred[idx]),
                n_samples=len(sub),
                n_boot=N_BOOT,
            )
            metrics = ordinal_metrics(y, pred)
            rows.append(
                {
                    "attribute": attribute,
                    "subgroup": str(value),
                    "n": len(sub),
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": balanced_accuracy(y, pred),
                    "bacc_ci_low": lo,
                    "bacc_ci_high": hi,
                    "within_one_accuracy": metrics["within_one_accuracy"],
                    "quadratic_weighted_kappa": metrics["quadratic_weighted_kappa"],
                    "macro_auc": macro_auc(y, probs),
                    "dense_share": float(sub["density"].isin(["C", "D"]).mean()),
                }
            )
    return pd.DataFrame(rows).round(4)


def forest_plot(table: pd.DataFrame, overall: float, overall_ci) -> None:
    ordering = ["view", "laterality", "age group", "implant", "cancer", "scanner"]
    entries, labels, group_marks = [], [], []
    for attribute in ordering:
        block = table[table["attribute"] == attribute].sort_values("subgroup")
        if block.empty:
            continue
        group_marks.append((len(entries), attribute))
        for _, row in block.iterrows():
            entries.append(row)
            labels.append(f"{row['subgroup']}  (n={int(row['n']):,})")

    height = 0.42 * len(entries) + 2.4
    fig, ax = plt.subplots(figsize=(8.6, height))
    ypos = np.arange(len(entries))[::-1]

    ax.axvspan(100 * overall_ci[0], 100 * overall_ci[1], color=GRID, zorder=0)
    ax.axvline(100 * overall, color=NEUTRAL, linestyle="--", linewidth=1.3, zorder=1)

    for y, row in zip(ypos, entries):
        below = row["bacc_ci_high"] < overall_ci[0]
        above = row["bacc_ci_low"] > overall_ci[1]
        colour = NEGATIVE if below else (POSITIVE if above else CATEGORICAL[0])
        if below:
            ax.annotate(
                f"{100 * (overall - row['balanced_accuracy']):.0f} points below",
                xy=(100 * row["bacc_ci_high"], y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=NEGATIVE,
                fontweight="bold",
            )
        ax.plot(
            [100 * row["bacc_ci_low"], 100 * row["bacc_ci_high"]],
            [y, y],
            color=colour,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
        )
        ax.plot(
            [100 * row["balanced_accuracy"]],
            [y],
            marker="o",
            markersize=7,
            color=colour,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=4,
        )

    ax.set_yticks(ypos, labels)
    for start, attribute in group_marks:
        ax.text(
            -0.015,
            ypos[start] + 0.55,
            attribute.upper(),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.5,
            color=INK_SECONDARY,
            fontweight="bold",
        )
    ax.set_xlabel("balanced accuracy (%)  ·  bars are 95% bootstrap intervals")
    ax.set_ylim(-0.8, len(entries) - 0.2)
    ax.grid(axis="y", visible=False)

    frame = pd.DataFrame(entries)
    losers = frame[frame["bacc_ci_high"] < overall_ci[0]]
    if losers.empty:
        title = "No subgroup is left behind"
        subtitle = f"every interval overlaps the whole-test-set band ({100 * overall:.1f}%)"
    else:
        worst = losers.loc[losers["balanced_accuracy"].idxmin()]
        title = f"One subgroup breaks the model: {worst['subgroup']}"
        subtitle = (
            f"{100 * (overall - worst['balanced_accuracy']):.0f} points below the "
            f"{100 * overall:.1f}% grey band, on {int(worst['n'])} images - "
            "the only gap wide enough to be real"
        )
    titled(ax, title, subtitle)
    fig.tight_layout()
    save_fig(fig, "subgroup_forest")


def implant_failure(df: pd.DataFrame) -> dict:
    """Where do the implant cases actually go? Row-normalised confusion, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    stats = {}
    for ax, (mask, name) in zip(
        axes,
        [(df["implant"] == 0, "Without implants"), (df["implant"] == 1, "With implants")],
    ):
        sub = df[mask]
        matrix = np.zeros((4, 4))
        for t, p in zip(sub["target"], sub["pred"]):
            matrix[t, p] += 1
        row_pct = 100 * matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1, None)
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                if matrix[i].sum() == 0:
                    continue
                ax.text(
                    j,
                    i,
                    f"{row_pct[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=SURFACE if row_pct[i, j] > 55 else INK,
                )
        ax.set_xticks(range(4), DENSITY_CLASSES)
        ax.set_yticks(range(4), DENSITY_CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        error = (sub["pred"] - sub["target"]).to_numpy()
        stats[name] = {
            "mae": float(np.abs(error).mean()),
            "signed_bias": float(error.mean()),
            "gross_error_share": float((np.abs(error) > 1).mean()),
        }
        titled(
            ax,
            name,
            f"n={len(sub):,} · mean error {np.abs(error).mean():.2f} grades · "
            f"{100 * (np.abs(error) > 1).mean():.1f}% off by two or more",
        )
    ratio = stats["With implants"]["gross_error_share"] / max(
        stats["Without implants"]["gross_error_share"], 1e-9
    )
    fig.text(
        0.5,
        -0.05,
        "Implants displace fibroglandular tissue and dominate the image. The errors are not "
        f"biased toward fatty or dense (signed bias {stats['With implants']['signed_bias']:+.2f} "
        f"grades) - they are simply much larger, with gross two-grade errors {ratio:.0f}x more "
        "common. No implant case in the test set is truly grade D.",
        ha="center",
        fontsize=9,
        color=INK_SECONDARY,
        wrap=True,
    )
    fig.tight_layout()
    save_fig(fig, "implant_failure")
    return {
        "implant_error_profile": stats,
        "gross_error_ratio_implant_vs_not": round(float(ratio), 1),
    }


def scanner_gap(table: pd.DataFrame) -> dict:
    scanners = table[table["attribute"] == "scanner"]
    if len(scanners) < 2:
        return {}
    best = scanners.loc[scanners["balanced_accuracy"].idxmax()]
    worst = scanners.loc[scanners["balanced_accuracy"].idxmin()]
    return {
        "best_scanner": best["subgroup"],
        "best_scanner_bacc": float(best["balanced_accuracy"]),
        "worst_scanner": worst["subgroup"],
        "worst_scanner_bacc": float(worst["balanced_accuracy"]),
        "scanner_gap_points": round(
            100 * float(best["balanced_accuracy"] - worst["balanced_accuracy"]), 2
        ),
        "scanner_intervals_overlap": bool(
            worst["bacc_ci_high"] >= best["bacc_ci_low"]
        ),
    }


def main() -> None:
    setup_style()
    header("Subgroup performance with confidence intervals")
    df = load_predictions()

    y = df["target"].to_numpy()
    pred = df["pred"].to_numpy()
    overall = balanced_accuracy(y, pred)
    overall_ci = bootstrap_ci(
        lambda idx: balanced_accuracy(y[idx], pred[idx]),
        n_samples=len(df),
        n_boot=N_BOOT,
    )
    print(
        f"  overall balanced accuracy {100 * overall:.2f}% "
        f"(95% CI {100 * overall_ci[0]:.2f}-{100 * overall_ci[1]:.2f})"
    )

    table = subgroup_rows(df)
    table = table.sort_values(["attribute", "subgroup"])
    save_table(table, "subgroup_performance")
    print(
        table[["attribute", "subgroup", "n", "balanced_accuracy", "bacc_ci_low",
               "bacc_ci_high", "macro_auc"]].to_string(index=False)
    )

    forest_plot(table, overall, overall_ci)
    implant_stats = implant_failure(df)

    flagged = table[
        (table["bacc_ci_high"] < overall_ci[0]) | (table["bacc_ci_low"] > overall_ci[1])
    ]
    print(
        f"  subgroups whose interval clears the overall interval: {len(flagged)}"
        + ("" if flagged.empty else "\n" + flagged[["attribute", "subgroup"]].to_string(index=False))
    )

    update_metrics(
        "subgroups",
        {
            "metric": "balanced accuracy, image level",
            "overall": float(overall),
            "overall_ci": [overall_ci[0], overall_ci[1]],
            "min_subgroup_size": MIN_SUBGROUP,
            "n_subgroups_tested": int(len(table)),
            "n_subgroups_significantly_different": int(len(flagged)),
            "spread_points": round(
                100 * float(table["balanced_accuracy"].max() - table["balanced_accuracy"].min()),
                2,
            ),
            **implant_stats,
            **scanner_gap(table),
        },
    )


if __name__ == "__main__":
    main()

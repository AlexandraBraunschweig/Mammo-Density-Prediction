"""Cohort description and clinical sanity checks on the metadata.

Runs on `meta.csv` alone - no images, no model, no GPU. It answers three questions
before any modelling happens:

1. What is in this cohort, and are the train/val/test splits comparable?
2. Do the density labels behave the way the clinical literature says they should
   (density falls with age, dense breasts carry higher cancer prevalence)?
3. Is anything in the metadata a shortcut or a confounder - in particular, is the
   acquisition device confounded with the split?
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mammo.config import (
    DENSITY_CLASSES,
)
from mammo.metadata import (
    load_meta,
    to_breast_level,
    to_study_level,
)
from mammo.metrics import (
    odds_ratio_ci,
    wilson_interval,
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

SPLITS = ["training", "validation", "test"]


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in SPLITS + ["all"]:
        sub = df if split == "all" else df[df["split"] == split]
        row = {
            "split": split,
            "images": len(sub),
            "studies": sub["study_id"].nunique(),
            "scanners": sub["machine_id"].nunique(),
            "median_age": sub["age"].median(),
            "cancer_rate_%": 100 * sub["cancer"].mean(),
            "implant_rate_%": 100 * sub["implant"].mean(),
        }
        for cls in DENSITY_CLASSES:
            row[f"{cls}_%"] = 100 * (sub["density"] == cls).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def plot_composition(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # --- density mix per split -------------------------------------------------------
    ax = axes[0]
    width = 0.72 / len(SPLITS)
    x = np.arange(len(DENSITY_CLASSES))
    for i, split in enumerate(SPLITS):
        sub = df[df["split"] == split]
        share = [100 * (sub["density"] == c).mean() for c in DENSITY_CLASSES]
        offset = (i - (len(SPLITS) - 1) / 2) * width
        ax.bar(
            x + offset,
            share,
            width=width * 0.92,
            color=CATEGORICAL[i],
            label=f"{split} (n={len(sub):,})",
            edgecolor=SURFACE,
            linewidth=1.2,
        )
    for xi, cls in zip(x, DENSITY_CLASSES):
        overall = 100 * (df["density"] == cls).mean()
        ax.text(
            xi,
            max(100 * (df[df["split"] == s]["density"] == cls).mean() for s in SPLITS) + 2,
            f"{overall:.0f}%",
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xticks(x, DENSITY_CLASSES)
    ax.set_xlabel("BI-RADS density class")
    ax.set_ylabel("share of split (%)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 62)
    titled(
        ax,
        "Class mix is stable across splits",
        "B and C hold 84% of the data; A and D are the hard, rare ends",
    )

    # --- age distribution ------------------------------------------------------------
    ax = axes[1]
    exams = to_study_level(df)
    ax.hist(
        exams["age"].dropna(),
        bins=np.arange(25, 95, 2.5),
        color=CATEGORICAL[0],
        edgecolor=SURFACE,
        linewidth=0.8,
    )
    median_age = exams["age"].median()
    ax.axvline(median_age, color=INK, linewidth=1.6, linestyle="--")
    ax.text(
        median_age + 1,
        ax.get_ylim()[1] * 0.92,
        f"median {median_age:.0f}",
        fontsize=9,
        color=INK,
    )
    ax.set_xlabel("age at screening (years)")
    ax.set_ylabel("exams")
    titled(
        ax,
        "A screening-age population",
        f"{len(exams):,} exams · IQR {exams['age'].quantile(0.25):.0f}"
        f"-{exams['age'].quantile(0.75):.0f} years",
    )

    # --- images per study ------------------------------------------------------------
    ax = axes[2]
    per_study = df.groupby("study_id").size().value_counts().sort_index()
    ax.bar(
        per_study.index.astype(str),
        per_study.to_numpy(),
        color=CATEGORICAL[0],
        width=0.6,
        edgecolor=SURFACE,
        linewidth=1.2,
    )
    ax.bar_label(
        ax.containers[0], fmt="%d", fontsize=8, color=INK_SECONDARY, padding=2
    )
    ax.set_xlabel("images in a study")
    ax.set_ylabel("studies")
    ax.set_ylim(0, per_study.max() * 1.2)
    four_share = 100 * per_study.get(4, 0) / per_study.sum()
    upto_six = 100 * per_study.loc[per_study.index <= 6].sum() / per_study.sum()
    titled(
        ax,
        "Exam size varies more than expected",
        f"only {four_share:.0f}% are the textbook four views; {upto_six:.0f}% have four to six",
    )

    fig.tight_layout()
    save_fig(fig, "cohort_composition")


def clinical_relationships(df: pd.DataFrame) -> dict:
    """Age vs density and cancer vs density - the two textbook relationships.

    Both are computed at the granularity the label actually has: age and density are
    recorded once per exam, cancer once per breast. Treating the 29,437 images as
    independent observations would quadruple the apparent sample size.
    """
    exams = to_study_level(df)
    breasts = to_breast_level(df)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))

    # --- age by density --------------------------------------------------------------
    ax = axes[0]
    data = [exams.loc[exams["density"] == c, "age"].dropna() for c in DENSITY_CLASSES]
    parts = ax.boxplot(
        data,
        patch_artist=True,
        widths=0.55,
        medianprops=dict(color=INK, linewidth=1.6),
        flierprops=dict(
            marker=".", markersize=2, markerfacecolor=NEUTRAL, markeredgecolor="none",
            alpha=0.3,
        ),
        whiskerprops=dict(color=NEUTRAL),
        capprops=dict(color=NEUTRAL),
    )
    for patch, colour in zip(parts["boxes"], DENSITY_COLORS):
        patch.set_facecolor(colour)
        patch.set_edgecolor(SURFACE)
        patch.set_linewidth(1.5)
    ax.set_xticks(range(1, 5), DENSITY_CLASSES)
    ax.set_xlabel("BI-RADS density class")
    ax.set_ylabel("age (years)")
    rho, p_age = stats.spearmanr(exams["label"], exams["age"], nan_policy="omit")
    titled(
        ax,
        "Denser breasts belong to younger women",
        f"{len(exams):,} exams · Spearman rho = {rho:.2f} "
        f"(p {'< 1e-300' if p_age == 0 else f'= {p_age:.0e}'})",
    )

    # --- cancer prevalence by density ------------------------------------------------
    # Cancer is recorded per breast, so this is the breast, not the image or the exam.
    ax = axes[1]
    rates, los, his = [], [], []
    for c in DENSITY_CLASSES:
        sub = breasts[breasts["density"] == c]
        k, n = int(sub["cancer"].sum()), len(sub)
        rates.append(100 * k / n)
        lo, hi = wilson_interval(k, n)
        los.append(100 * lo)
        his.append(100 * hi)
    bars = ax.bar(
        DENSITY_CLASSES,
        rates,
        color=DENSITY_COLORS,
        width=0.6,
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    ax.errorbar(
        DENSITY_CLASSES,
        rates,
        yerr=[np.array(rates) - np.array(los), np.array(his) - np.array(rates)],
        fmt="none",
        ecolor=INK_SECONDARY,
        elinewidth=1.2,
        capsize=4,
    )
    ax.bar_label(bars, fmt="%.1f%%", fontsize=9, color=INK, padding=10)
    ax.set_ylabel("cancer prevalence per breast (%)")
    ax.set_xlabel("BI-RADS density class")
    ax.set_ylim(0, max(his) * 1.35)

    dense = breasts["density"].isin(["C", "D"])
    a = int(breasts.loc[dense, "cancer"].sum())
    b = int(dense.sum()) - a
    c_ = int(breasts.loc[~dense, "cancer"].sum())
    d_ = int((~dense).sum()) - c_
    odds_ratio, or_lo, or_hi, or_mde = odds_ratio_ci(a, b, c_, d_)
    _, p_cancer = stats.fisher_exact([[a, b], [c_, d_]])
    n_events = a + c_
    titled(
        ax,
        "No density-cancer signal here",
        f"C/D vs A/B odds ratio {odds_ratio:.2f} (95% CI {or_lo:.2f}-{or_hi:.2f}, p = {p_cancer:.2f}) · "
        f"only {n_events} cancer breasts",
    )
    ax.text(
        0.0,
        -0.32,
        f"Underpowered by design: with {n_events} events this sample can only detect "
        f"OR $\\geq$ {or_mde:.2f} at 80% power,\nand screening cohorts report "
        "OR $\\approx$ 1.2-2.1. A null result here is expected, not evidence of no effect.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=INK_SECONDARY,
        va="top",
    )

    # --- density trend across age groups ---------------------------------------------
    ax = axes[2]
    grouped = (
        exams.groupby("age_group", observed=True)["density"]
        .value_counts(normalize=True)
        .unstack()
        .reindex(columns=DENSITY_CLASSES)
        .fillna(0)
        * 100
    )
    bottom = np.zeros(len(grouped))
    for cls, colour in zip(DENSITY_CLASSES, DENSITY_COLORS):
        ax.bar(
            grouped.index.astype(str),
            grouped[cls],
            bottom=bottom,
            color=colour,
            label=cls,
            width=0.7,
            edgecolor=SURFACE,
            linewidth=2,
        )
        bottom += grouped[cls].to_numpy()
    ax.set_ylabel("share of exams (%)")
    ax.set_xlabel("age group")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", labelsize=8.5, rotation=30)
    ax.legend(title="density", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    titled(
        ax,
        "The dense fraction shrinks with age",
        "Involution replaces fibroglandular tissue with fat",
    )

    fig.tight_layout()
    save_fig(fig, "clinical_relationships")

    per_class = []
    for c in DENSITY_CLASSES:
        exam_sub = exams[exams["density"] == c]
        breast_sub = breasts[breasts["density"] == c]
        lo, hi = wilson_interval(int(breast_sub["cancer"].sum()), len(breast_sub))
        per_class.append(
            {
                "density": c,
                "exams": len(exam_sub),
                "breasts": len(breast_sub),
                "median_age": exam_sub["age"].median(),
                "cancer_breasts": int(breast_sub["cancer"].sum()),
                "cancer_rate_%": round(100 * breast_sub["cancer"].mean(), 3),
                "cancer_ci_low_%": round(100 * lo, 3),
                "cancer_ci_high_%": round(100 * hi, 3),
            }
        )
    save_table(pd.DataFrame(per_class), "density_clinical_profile")

    return {
        "unit_of_analysis": "age/density per exam, cancer per breast",
        "n_exams": int(len(exams)),
        "n_breasts": int(len(breasts)),
        "age_density_spearman_rho": float(rho),
        "cancer_odds_ratio_dense_vs_fatty": float(odds_ratio),
        "cancer_odds_ratio_ci": [or_lo, or_hi],
        "cancer_fisher_p": float(p_cancer),
        "cancer_events": int(n_events),
        "min_detectable_odds_ratio_80pct_power": float(or_mde),
    }


def scanner_analysis(df: pd.DataFrame) -> dict:
    """Is the acquisition device confounded with the split or with the label?"""
    by_machine = (
        df.groupby("machine_id")
        .agg(
            images=("image_id", "size"),
            dense_share=("density", lambda s: s.isin(["C", "D"]).mean()),
            median_age=("age", "median"),
        )
        .sort_values("images", ascending=False)
    )
    splits_per_machine = df.groupby("machine_id")["split"].nunique()
    machine_split = (
        df.groupby(["machine_id", "split"]).size().unstack(fill_value=0)
    )
    test_machines = set(df.loc[df["split"] == "test", "machine_id"])
    train_machines = set(df.loc[df["split"] == "training", "machine_id"])
    unseen = test_machines - train_machines

    by_machine["splits_covered"] = splits_per_machine
    save_table(by_machine.reset_index().round(3), "scanner_profile")

    order = by_machine.index
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2))

    ax = axes[0]
    shares = (
        df.groupby("machine_id")["density"]
        .value_counts(normalize=True)
        .unstack()
        .reindex(index=order, columns=DENSITY_CLASSES)
        .fillna(0)
        * 100
    )
    bottom = np.zeros(len(shares))
    ypos = np.arange(len(shares))
    for cls, colour in zip(DENSITY_CLASSES, DENSITY_COLORS):
        ax.barh(
            ypos,
            shares[cls],
            left=bottom,
            color=colour,
            label=cls,
            height=0.7,
            edgecolor=SURFACE,
            linewidth=2,
        )
        bottom += shares[cls].to_numpy()
    ax.set_yticks(
        ypos, [f"#{m}  (n={by_machine.loc[m, 'images']:,})" for m in shares.index]
    )
    ax.invert_yaxis()
    ax.set_xlabel("share of that scanner's images (%)")
    ax.set_ylabel("scanner (machine_id)")
    ax.set_xlim(0, 100)
    ax.legend(title="density", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    spread = by_machine["dense_share"]
    titled(
        ax,
        "Case mix differs sharply by scanner",
        f"dense (C/D) share ranges {100 * spread.min():.0f}%-{100 * spread.max():.0f}% "
        f"across the {len(by_machine)} devices",
    )

    ax = axes[1]
    counts = machine_split.reindex(index=order, columns=SPLITS).fillna(0)
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    bottom = np.zeros(len(pct))
    ypos = np.arange(len(pct))
    for i, split in enumerate(SPLITS):
        ax.barh(
            ypos,
            pct[split],
            left=bottom,
            color=CATEGORICAL[i],
            label=split,
            height=0.7,
            edgecolor=SURFACE,
            linewidth=2,
        )
        bottom += pct[split].to_numpy()
    ax.set_yticks(ypos, [f"#{m}" for m in pct.index])
    ax.invert_yaxis()
    ax.set_xlabel("share of that scanner's images (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    dominant = by_machine.index[0]
    dominant_share = 100 * by_machine["images"].iloc[0] / len(df)
    titled(
        ax,
        "Splits cut across scanners, not between them",
        f"{len(test_machines - unseen)}/{len(test_machines)} test scanners are also in training, "
        f"so the test set measures in-distribution accuracy only",
    )

    fig.tight_layout()
    save_fig(fig, "scanner_composition")

    return {
        "n_scanners": int(df["machine_id"].nunique()),
        "n_test_scanners": len(test_machines),
        "n_test_scanners_unseen_in_training": len(unseen),
        "dominant_scanner": int(dominant),
        "dominant_scanner_share_%": round(float(dominant_share), 1),
        "dense_share_min": float(spread.min()),
        "dense_share_max": float(spread.max()),
    }


def label_granularity(df: pd.DataFrame) -> dict:
    """Is density recorded per exam, per breast, or per image?

    This decides whether it is legitimate to pool the four images of one exam.
    """
    per_breast = df.groupby(["study_id", "laterality"])["density"].nunique()
    per_study = df.groupby("study_id")["density"].nunique()
    stats_out = {
        "breasts_with_consistent_label_%": float(100 * (per_breast == 1).mean()),
        "studies_with_consistent_label_%": float(100 * (per_study == 1).mean()),
        "n_breasts": int(len(per_breast)),
        "n_studies": int(len(per_study)),
    }
    print(
        f"  identical label across both views of a breast: "
        f"{stats_out['breasts_with_consistent_label_%']:.1f}%"
    )
    print(
        f"  identical label across the whole exam (L and R): "
        f"{stats_out['studies_with_consistent_label_%']:.1f}%"
    )
    return stats_out


def main() -> None:
    setup_style()
    header("Cohort description and clinical checks")
    df = load_meta()

    summary = cohort_summary(df)
    save_table(summary, "cohort_summary")
    print(summary.to_string(index=False))

    plot_composition(df)
    clinical = clinical_relationships(df)
    scanners = scanner_analysis(df)
    granularity = label_granularity(df)

    update_metrics(
        "dataset",
        {
            "n_images": int(len(df)),
            "n_studies": int(df["study_id"].nunique()),
            "class_share_%": {
                c: round(100 * float((df["density"] == c).mean()), 2)
                for c in DENSITY_CLASSES
            },
            "median_age": float(df["age"].median()),
            "cancer_rate_%": round(100 * float(df["cancer"].mean()), 3),
            "implant_rate_%": round(100 * float(df["implant"].mean()), 3),
            **clinical,
            **scanners,
            **granularity,
        },
    )


if __name__ == "__main__":
    main()

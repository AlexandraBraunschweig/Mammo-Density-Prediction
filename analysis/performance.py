"""What the headline AUC hides: ordinal error, calibration, and when to defer.

A macro one-vs-rest AUC of 0.92 is a poor summary of a four-way *ordered* grading task.
This script measures what it hides:

* ordinal metrics - confusing A with D is not the same mistake as confusing B with C;
* two decoding rules - plain argmax versus thresholding the expected class;
* calibration - are the probabilities usable as confidence, and does temperature
  scaling fix them;
* selective prediction - how good does the model get if it is allowed to hand the
  hardest cases to a radiologist.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from mammo.config import (
    DENSITY_CLASSES,
    NUM_CLASSES,
)
from mammo.metadata import (
    load_predictions,
    probabilities_of,
)
from mammo.metrics import (
    balanced_accuracy,
    expected_calibration_error,
    macro_auc,
    ordinal_metrics,
)
from mammo.plotting import (
    CATEGORICAL,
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


def overall_metrics(df: pd.DataFrame) -> dict:
    probs = probabilities_of(df)
    y = df["target"].to_numpy()
    metrics = ordinal_metrics(y, df["pred"].to_numpy())
    metrics["balanced_accuracy"] = balanced_accuracy(y, df["pred"].to_numpy())
    metrics["macro_auc"] = macro_auc(y, probs)
    return metrics


def per_class_table(df: pd.DataFrame) -> pd.DataFrame:
    y = df["target"].to_numpy()
    pred = df["pred"].to_numpy()
    probs = probabilities_of(df)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=range(NUM_CLASSES), zero_division=0
    )
    rows = []
    for i, cls in enumerate(DENSITY_CLASSES):
        rows.append(
            {
                "density": cls,
                "support": int(support[i]),
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "auc_ovr": round(float(roc_auc_score((y == i).astype(int), probs[:, i])), 4),
            }
        )
    return pd.DataFrame(rows)


def decoding_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """argmax vs thresholding the expected class - two ways to read the same softmax.

    For an ordered target the posterior mean carries information argmax throws away:
    a case split evenly between B and D should be graded C, but argmax picks one end.
    """
    y = df["target"].to_numpy()
    expected = df["expected_class"].to_numpy()
    thresholded = np.digitize(expected, [0.5, 1.5, 2.5])
    rows = []
    for name, pred in [("argmax", df["pred"].to_numpy()), ("expected-class", thresholded)]:
        m = ordinal_metrics(y, pred)
        m["decoding"] = name
        m["balanced_accuracy"] = balanced_accuracy(y, pred)
        rows.append(m)
    out = pd.DataFrame(rows)[
        [
            "decoding",
            "accuracy",
            "balanced_accuracy",
            "within_one_accuracy",
            "mean_absolute_error",
            "quadratic_weighted_kappa",
        ]
    ]
    return out.round(4)


def plot_confusion(df: pd.DataFrame) -> np.ndarray:
    y = df["target"].to_numpy()
    pred = df["pred"].to_numpy()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    row_pct = 100 * cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, matrix, fmt, title, subtitle in [
        (axes[0], cm, "{:,}", "Where the errors land", "test-set image counts"),
        (
            axes[1],
            row_pct,
            "{:.0f}%",
            "Almost every error is one grade off",
            "row-normalised: recall on the diagonal",
        ),
    ]:
        im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                value = matrix[i, j]
                ax.text(
                    j,
                    i,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=SURFACE if row_pct[i, j] > 55 else INK,
                )
        ax.set_xticks(range(NUM_CLASSES), DENSITY_CLASSES)
        ax.set_yticks(range(NUM_CLASSES), DENSITY_CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        titled(ax, title, subtitle)
    fig.colorbar(im, ax=axes, shrink=0.75, label="row share (%)")
    save_fig(fig, "confusion_matrix")
    return cm


def temperature_scale(df: pd.DataFrame, seed: int = 0) -> dict:
    """Fit a single temperature on half the test set, measure the effect on the other half.

    Fitting and evaluating on the same data would flatter the result, so the split is
    explicit. In a production setting the temperature belongs on the validation set.

    Note the outcome: the fitted temperature is *below* 1, i.e. the NLL-optimal fix is to
    sharpen rather than soften, and it makes ECE worse. The network was trained with
    `label_smoothing=0.1`, which is a known calibration regulariser - there is simply
    nothing left for temperature scaling to correct.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    fit_idx, eval_idx = idx[: len(df) // 2], idx[len(df) // 2 :]

    log_probs = np.log(np.clip(probabilities_of(df), 1e-12, None))
    y = df["target"].to_numpy()

    def nll(temperature: float, rows) -> float:
        scaled = log_probs[rows] / temperature
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)
        return float(-np.log(np.clip(probs[np.arange(len(rows)), y[rows]], 1e-12, None)).mean())

    result = minimize_scalar(lambda t: nll(t, fit_idx), bounds=(0.25, 8.0), method="bounded")
    temperature = float(result.x)

    def scaled_probs(rows, t):
        scaled = log_probs[rows] / t
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        p = np.exp(scaled)
        return p / p.sum(axis=1, keepdims=True)

    before = scaled_probs(eval_idx, 1.0)
    after = scaled_probs(eval_idx, temperature)
    correct = (before.argmax(axis=1) == y[eval_idx]).astype(float)
    return {
        "temperature": temperature,
        "eval_n": len(eval_idx),
        "ece_before": expected_calibration_error(before.max(axis=1), correct),
        "ece_after": expected_calibration_error(after.max(axis=1), correct),
        "nll_before": nll(1.0, eval_idx),
        "nll_after": nll(temperature, eval_idx),
        "_eval_idx": eval_idx,
        "_before": before,
        "_after": after,
        "_correct": correct,
    }


def plot_calibration(df: pd.DataFrame, temp: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    edges = np.linspace(0.25, 1.0, 16)
    for probs, colour, label in [
        (temp["_before"], CATEGORICAL[0], f"as trained (ECE {temp['ece_before']:.3f})"),
        (
            temp["_after"],
            CATEGORICAL[1],
            f"temperature-scaled, T = {temp['temperature']:.2f} (ECE {temp['ece_after']:.3f})",
        ),
    ]:
        conf = probs.max(axis=1)
        correct = (probs.argmax(axis=1) == df["target"].to_numpy()[temp["_eval_idx"]]).astype(float)
        accs, xs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 20:
                accs.append(correct[m].mean())
                xs.append(conf[m].mean())
        ax.plot(xs, accs, marker="o", markersize=5, linewidth=2, color=colour, label=label)
    ax.plot([0.25, 1], [0.25, 1], linestyle="--", linewidth=1.2, color=NEUTRAL, label="perfect")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("observed accuracy")
    ax.legend(loc="upper left")
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(0.25, 1.0)
    gap = float(df["confidence"].mean() - df["correct"].mean())
    titled(
        ax,
        "The probabilities are already honest",
        f"held-out half (n={temp['eval_n']:,}) · runs {abs(gap) * 100:.1f} pts "
        "under-confident, so there is nothing to fix",
    )

    ax = axes[1]
    correct = df["correct"].to_numpy()
    bins = np.linspace(0.25, 1.0, 30)
    for mask, colour, label in [
        (correct, POSITIVE, f"correct (n={correct.sum():,})"),
        (~correct, NEGATIVE, f"wrong (n={(~correct).sum():,})"),
    ]:
        ax.hist(
            df.loc[mask, "confidence"],
            bins=bins,
            density=True,
            histtype="stepfilled",
            color=colour,
            alpha=0.35,
        )
        ax.hist(
            df.loc[mask, "confidence"],
            bins=bins,
            density=True,
            histtype="step",
            color=colour,
            linewidth=2,
            label=label,
        )
    ax.set_xlabel("confidence (max softmax)")
    ax.set_ylabel("density within group")
    ax.legend(loc="upper left")
    median_correct = df.loc[correct, "confidence"].median()
    median_wrong = df.loc[~correct, "confidence"].median()
    titled(
        ax,
        "Confidence does separate right from wrong",
        f"median confidence {median_correct:.2f} when right vs {median_wrong:.2f} when wrong",
    )

    fig.tight_layout()
    save_fig(fig, "calibration")


def selective_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy if the least-confident share of cases is deferred to a human reader."""
    order = np.argsort(-df["confidence"].to_numpy())
    y = df["target"].to_numpy()[order]
    pred = df["pred"].to_numpy()[order]
    n = len(df)

    coverages = np.linspace(0.05, 1.0, 96)
    accs, kappas, within = [], [], []
    for cov in coverages:
        k = max(int(round(cov * n)), 20)
        accs.append((y[:k] == pred[:k]).mean())
        within.append((np.abs(y[:k] - pred[:k]) <= 1).mean())
        kappas.append(ordinal_metrics(y[:k], pred[:k])["quadratic_weighted_kappa"])

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(100 * coverages, 100 * np.array(accs), linewidth=2.4, color=CATEGORICAL[0])
    full_acc = (y == pred).mean()
    ax.axhline(100 * full_acc, linestyle="--", linewidth=1.2, color=NEUTRAL)
    ax.text(
        101,
        100 * full_acc,
        f"read everything\n{100 * full_acc:.1f}%",
        fontsize=9,
        color=INK_SECONDARY,
        va="center",
    )
    for cov, dy in [(0.5, 2.2), (0.75, 2.2)]:
        k = int(cov * n)
        acc = (y[:k] == pred[:k]).mean()
        ax.plot([100 * cov], [100 * acc], marker="o", markersize=8, color=CATEGORICAL[0],
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
        ax.annotate(
            f"defer the hardest {100 - 100 * cov:.0f}%\n{100 * acc:.1f}% correct on the rest",
            xy=(100 * cov, 100 * acc),
            xytext=(100 * cov - 1, 100 * acc + dy),
            fontsize=9,
            color=INK,
            ha="left",
        )
    ax.set_xlabel("share of cases the model reads itself (%)")
    ax.set_ylabel("accuracy on the cases it reads (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(69, 92)
    titled(
        ax,
        "Deferring the uncertain cases buys real accuracy",
        "cases ranked by softmax confidence; the rest would go to a radiologist",
    )
    fig.tight_layout()
    save_fig(fig, "selective_prediction")

    rows = []
    for cov in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
        k = int(cov * n)
        rows.append(
            {
                "coverage_%": int(100 * cov),
                "cases_read": k,
                "accuracy_%": round(100 * (y[:k] == pred[:k]).mean(), 2),
                "within_one_%": round(100 * (np.abs(y[:k] - pred[:k]) <= 1).mean(), 2),
                "qwk": round(ordinal_metrics(y[:k], pred[:k])["quadratic_weighted_kappa"], 4),
                "confidence_threshold": round(float(np.sort(df["confidence"])[::-1][k - 1]), 3),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    setup_style()
    header("Model performance beyond AUC")
    df = load_predictions()
    print(f"  test images: {len(df):,}")

    overall = overall_metrics(df)
    print("  " + "  ".join(f"{k}={v:.4f}" for k, v in overall.items() if k != "n"))

    per_class = per_class_table(df)
    save_table(per_class, "per_class_metrics")
    print(per_class.to_string(index=False))

    decoding = decoding_comparison(df)
    save_table(decoding, "decoding_comparison")
    print(decoding.to_string(index=False))

    cm = plot_confusion(df)
    adjacent = float(
        sum(cm[i, j] for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if abs(i - j) == 1)
    )
    far = float(
        sum(cm[i, j] for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if abs(i - j) > 1)
    )
    print(f"  errors one grade away: {adjacent:.0f}, two or more: {far:.0f}")

    temp = temperature_scale(df)
    plot_calibration(df, temp)
    print(
        f"  ECE {temp['ece_before']:.4f} -> {temp['ece_after']:.4f} "
        f"with T={temp['temperature']:.3f}"
    )

    coverage = selective_prediction(df)
    save_table(coverage, "selective_prediction")
    print(coverage.to_string(index=False))

    update_metrics(
        "performance",
        {
            **overall,
            "errors_one_grade_off": adjacent,
            "errors_two_or_more_grades_off": far,
            "share_of_errors_adjacent_%": round(100 * adjacent / (adjacent + far), 2),
            "temperature": temp["temperature"],
            "ece_before": temp["ece_before"],
            "ece_after": temp["ece_after"],
            "accuracy_at_50pct_coverage": float(
                coverage.loc[coverage["coverage_%"] == 50, "accuracy_%"].iloc[0]
            ),
            "per_class": per_class.to_dict(orient="records"),
        },
    )


if __name__ == "__main__":
    main()

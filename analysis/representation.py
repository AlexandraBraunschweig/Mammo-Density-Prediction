"""What did the network actually learn to encode?

The usual move is to project the 2048-d features to 2-d and colour the scatter by the
label. But a projection can only show what survives the projection, so this script asks
the question directly: train a linear probe on the frozen features to predict each
metadata attribute, and compare it against the majority-class baseline.

An attribute that a linear probe can read off the features is an attribute the
representation encodes. For `view` that is expected and harmless - a CC and an MLO
image genuinely look different. For `machine_id` it is a warning: the features carry
an acquisition signature, which is exactly what breaks when a model meets a new
scanner.

The script first verifies that the saved embeddings really are the penultimate features
of the saved checkpoint, by pushing them through the stored classifier head and
checking the result against the stored predictions.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from mammo.config import (
    CHECKPOINT,
    CLASS_COLUMNS,
    DENSITY_CLASSES,
    EMBEDDINGS_CSV,
    PROJECTIONS_CSV,
    TABLE_DIR,
)
from mammo.metadata import (
    load_predictions,
    require,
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

N_COMPONENTS = 64
MIN_CLASS = 100


def verify_against_checkpoint(embeddings: np.ndarray, df: pd.DataFrame) -> dict:
    """Push the embeddings through the checkpoint's own classifier head.

    ResNet-50's head here is `Sequential(Dropout, Linear(2048, 4))`, and dropout is a
    no-op at eval time, so the stored predictions must be recoverable exactly. If they
    are, the embedding rows line up with the prediction rows and both came from the
    same weights - worth confirming before drawing conclusions from either.
    """
    if not CHECKPOINT.exists():
        print("  checkpoint not found - skipping the round-trip check")
        return {"verified": False}

    import torch

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
    weight = state["model.fc.1.weight"].numpy()
    bias = state["model.fc.1.bias"].numpy()

    logits = embeddings @ weight.T + bias
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    stored = df[CLASS_COLUMNS].to_numpy()
    max_diff = float(np.abs(probs - stored).max())
    agreement = float((probs.argmax(axis=1) == stored.argmax(axis=1)).mean())
    print(
        f"  round-trip through the stored head: max |Δp| = {max_diff:.2e}, "
        f"argmax agreement {100 * agreement:.2f}%"
    )
    return {"verified": max_diff < 1e-4, "max_prob_diff": max_diff, "argmax_agreement": agreement}


def linear_probes(features: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """One five-fold logistic probe per attribute, scored against its own baseline."""
    targets = {
        "density (the training target)": df["density"],
        "view (CC / MLO)": df["view"],
        "laterality (L / R)": df["laterality"],
        "scanner id": df["machine_id"].map(lambda m: f"#{m}"),
        "age group": df["age_group"].astype(str),
        "implant": df["implant"].map({0: "no", 1: "yes"}),
        "cancer": df["cancer"].map({0: "no", 1: "yes"}),
    }

    rows = []
    for name, series in targets.items():
        y = series.to_numpy()
        keep = pd.Series(y).map(pd.Series(y).value_counts()) >= MIN_CLASS
        keep = keep.to_numpy() & (pd.Series(y).notna().to_numpy()) & (y != "nan")
        X, y_keep = features[keep], y[keep]
        if len(np.unique(y_keep)) < 2:
            continue

        probe = LogisticRegression(max_iter=3000)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        pred = cross_val_predict(probe, X, y_keep, cv=cv, n_jobs=-1)
        score = balanced_accuracy_score(y_keep, pred)
        chance = 1.0 / len(np.unique(y_keep))
        rows.append(
            {
                "attribute": name,
                "n": int(keep.sum()),
                "classes": int(len(np.unique(y_keep))),
                "balanced_accuracy": round(float(score), 4),
                "chance": round(float(chance), 4),
                "lift_over_chance": round(float(score - chance), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("lift_over_chance", ascending=False)


def plot_probes(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ypos = np.arange(len(table))[::-1]
    for y, (_, row) in zip(ypos, table.iterrows()):
        ax.barh(
            y,
            100 * row["balanced_accuracy"],
            height=0.62,
            color=CATEGORICAL[0] if row["lift_over_chance"] > 0.1 else NEUTRAL,
            edgecolor=SURFACE,
            linewidth=1.2,
            zorder=3,
        )
        ax.plot(
            [100 * row["chance"], 100 * row["chance"]],
            [y - 0.36, y + 0.36],
            color=INK,
            linewidth=2,
            zorder=4,
        )
        ax.text(
            100 * row["balanced_accuracy"] + 1.2,
            y,
            f"{100 * row['balanced_accuracy']:.0f}%",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(ypos, [f"{r.attribute}\n({r.classes} classes)" for r in table.itertuples()])
    ax.set_xlabel("balanced accuracy of a linear probe on the frozen features (%)")
    ax.set_xlim(0, 104)
    ax.grid(axis="y", visible=False)
    ax.text(
        0.985,
        0.06,
        "black tick = chance",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
        color=INK_SECONDARY,
    )
    titled(
        ax,
        "The features encode far more than density",
        "scanner identity is the awkward one · laterality sits exactly at chance because "
        "training flipped images horizontally at random",
    )
    fig.tight_layout()
    save_fig(fig, "linear_probes")


def neighbourhood_quality(features: np.ndarray, df: pd.DataFrame) -> dict:
    """Is the density signal local? A k-NN probe answers that without any training."""
    y = df["target"].to_numpy()
    knn = KNeighborsClassifier(n_neighbors=15, metric="cosine", n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pred = cross_val_predict(knn, features, y, cv=cv, n_jobs=-1)
    out = {
        "knn15_accuracy": float((pred == y).mean()),
        "knn15_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "knn15_within_one": float((np.abs(pred - y) <= 1).mean()),
    }
    sample = np.random.default_rng(0).choice(len(features), size=min(3000, len(features)), replace=False)
    for name, labels in [
        ("density", df["target"].to_numpy()),
        ("view", pd.factorize(df["view"])[0]),
        ("scanner", pd.factorize(df["machine_id"])[0]),
    ]:
        out[f"silhouette_{name}"] = float(silhouette_score(features[sample], labels[sample]))
    return out


def plot_projection(df: pd.DataFrame) -> None:
    """The same t-SNE map, recoloured by three different attributes."""
    if not PROJECTIONS_CSV.exists():
        print("  pca_and_tsne.csv not found - skipping the projection figure")
        return
    proj = pd.read_csv(PROJECTIONS_CSV)[["image_id", "tsne_1", "tsne_2"]]
    merged = df.merge(proj, on="image_id", how="inner")
    if merged.empty:
        return

    # Draw in random order: painting one class after another puts the last class on top
    # and invents structure that is not there.
    merged = merged.sample(frac=1.0, random_state=0)
    top = merged["machine_id"].value_counts().head(3).index

    layers = [
        (
            "Coloured by density",
            "the training signal, and the one gradient the map really does show",
            merged["density"],
            DENSITY_CLASSES,
            DENSITY_COLORS,
            "density",
        ),
        (
            "Coloured by view",
            "mixed to the eye - yet a linear probe separates them 93% of the time",
            merged["view"],
            ["CC", "MLO"],
            CATEGORICAL[:2],
            "view",
        ),
        (
            "Coloured by scanner",
            "no clusters either - yet scanner id is 60% decodable (chance 20%)",
            merged["machine_id"].map(lambda m: f"#{m}" if m in top else "other"),
            [f"#{m}" for m in top] + ["other"],
            list(CATEGORICAL[:3]) + [NEUTRAL],
            "scanner",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))
    for ax, (title, subtitle, series, order, colours, legend_title) in zip(axes, layers):
        lookup = dict(zip(order, colours))
        ax.scatter(
            merged["tsne_1"],
            merged["tsne_2"],
            c=series.map(lookup).to_numpy(),
            s=4,
            alpha=0.6,
            linewidths=0,
        )
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=lookup[o], label=str(o))
            for o in order
        ]
        ax.legend(
            handles=handles,
            title=legend_title,
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
        )
        titled(ax, title, subtitle)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.text(
        0.5,
        -0.03,
        "t-SNE is a two-dimensional shadow of a 2048-dimensional space. Structure that is "
        "invisible in the map can still be perfectly decodable, which is why the probes in "
        "the previous figure - not this picture - are the evidence.",
        ha="center",
        fontsize=9,
        color=INK_SECONDARY,
    )
    fig.tight_layout()
    save_fig(fig, "embedding_projection")


def main() -> None:
    setup_style()
    header("What the features encode")
    require(
        EMBEDDINGS_CSV,
        "Run `mammo embed` to export embeddings.csv (88 MB, not tracked in git).",
    )

    df = load_predictions()
    embeddings = pd.read_csv(EMBEDDINGS_CSV).to_numpy(dtype=np.float32)
    print(f"  embeddings: {embeddings.shape[0]:,} x {embeddings.shape[1]}")
    if len(embeddings) != len(df):
        raise SystemExit("embeddings.csv and predictions.csv have different lengths")

    check = verify_against_checkpoint(embeddings, df)

    pca = PCA(n_components=N_COMPONENTS, random_state=0)
    reduced = pca.fit_transform(embeddings)
    explained = float(pca.explained_variance_ratio_.sum())
    print(f"  PCA-{N_COMPONENTS} keeps {100 * explained:.1f}% of the variance")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = TABLE_DIR / f"embeddings_pca{N_COMPONENTS}.npz"
    np.savez_compressed(
        npz_path,
        features=reduced.astype(np.float32),
        image_id=df["image_id"].to_numpy(),
        target=df["target"].to_numpy(),
    )
    print(f"  cached  -> {npz_path.name} ({npz_path.stat().st_size / 1e6:.1f} MB)")

    features = StandardScaler().fit_transform(reduced)

    probes = linear_probes(features, df)
    save_table(probes, "linear_probes")
    print(probes.to_string(index=False))
    plot_probes(probes)

    neighbours = neighbourhood_quality(features, df)
    for k, v in neighbours.items():
        print(f"  {k}: {v:.4f}")

    plot_projection(df)

    update_metrics(
        "embeddings",
        {
            "dimensions": int(embeddings.shape[1]),
            "pca_components": N_COMPONENTS,
            "pca_explained_variance": round(explained, 4),
            "checkpoint_roundtrip": check,
            **neighbours,
            "probes": probes.to_dict(orient="records"),
        },
    )


if __name__ == "__main__":
    main()

"""Turning a trained checkpoint into the CSVs the analysis layer reads.

Three products:

``predictions.csv``   posterior over the four grades for every test image
``embeddings.csv``    penultimate features for the same images, in the same row order
``pca_and_tsne.csv``  low-dimensional projections joined with the metadata

Row order matters: the embedding file and the prediction file are written from the same
unshuffled test loader, which is what allows the analysis to push embeddings back through
the classifier head and check they reproduce the predictions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from .config import (
    CHECKPOINT,
    CLASS_COLUMNS,
    EMBEDDINGS_CSV,
    INT_TO_DENSITY,
    META_CSV,
    NUM_CLASSES,
    PRED_CSV,
    PROJECTIONS_CSV,
)
from .dataset import MammogramDataModule
from .imaging import to_model_input
from .models import DensityClassifier, EmbeddingExtractor, TTAClassifier, load_classifier


def _trainer() -> pl.Trainer:
    return pl.Trainer(accelerator="auto", devices=1, logger=False, enable_checkpointing=False)


def predict_test_set(
    checkpoint: Path = CHECKPOINT,
    backbone: str = "resnet50",
    output: Path = PRED_CSV,
    tta: int = 0,
    batch_size: int = 256,
    num_workers: int = 4,
) -> pd.DataFrame:
    """Score every test image and write the posteriors to CSV."""
    model_class = TTAClassifier if tta else DensityClassifier
    kwargs = {"n_augmentations": tta} if tta else {}
    model = model_class.load_from_checkpoint(
        checkpoint, map_location="cpu", backbone=backbone, pretrained=False, **kwargs
    )

    data = MammogramDataModule(batch_size=batch_size, num_workers=num_workers)
    _trainer().test(model=model, datamodule=data)

    collected = model.collected()
    frame = pd.DataFrame(collected["predictions"].numpy(), columns=CLASS_COLUMNS)
    frame["target"] = collected["targets"].numpy()
    frame["study_id"] = collected["study_ids"].numpy()
    frame["image_id"] = collected["image_ids"].numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"wrote {len(frame):,} predictions -> {output}")
    return frame


def extract_embeddings(
    checkpoint: Path = CHECKPOINT,
    backbone: str = "resnet50",
    output: Path = EMBEDDINGS_CSV,
    batch_size: int = 256,
    num_workers: int = 4,
) -> np.ndarray:
    """Write penultimate features for the test set, in test-loader order."""
    model = EmbeddingExtractor.load_from_checkpoint(
        checkpoint, map_location="cpu", backbone=backbone, pretrained=False
    )
    data = MammogramDataModule(batch_size=batch_size, num_workers=num_workers)
    _trainer().test(model=model, datamodule=data)

    embeddings = model.collected()["embeddings"].numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(embeddings).to_csv(output, index=False)
    print(f"wrote embeddings {embeddings.shape} -> {output}")
    return embeddings


def build_projections(
    embeddings_csv: Path = EMBEDDINGS_CSV,
    predictions_csv: Path = PRED_CSV,
    meta_csv: Path = META_CSV,
    output: Path = PROJECTIONS_CSV,
    n_components: int = 4,
    seed: int = 0,
) -> pd.DataFrame:
    """PCA and t-SNE projections of the embeddings, joined with predictions and metadata."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    embeddings = pd.read_csv(embeddings_csv).to_numpy()
    predictions = pd.read_csv(predictions_csv)
    meta = pd.read_csv(meta_csv)

    frame = predictions.merge(meta, how="inner", on=["image_id", "study_id"])
    if len(frame) != len(embeddings):
        raise SystemExit("predictions/metadata join does not match the embedding count")

    principal = PCA(n_components=n_components, random_state=seed).fit_transform(embeddings)
    for i in range(n_components):
        frame[f"pca_{i + 1}"] = principal[:, i]

    projected = TSNE(
        n_components=2, init="random", learning_rate="auto", random_state=seed
    ).fit_transform(principal)
    frame["tsne_1"], frame["tsne_2"] = projected[:, 0], projected[:, 1]

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"wrote projections -> {output}")
    return frame


def grade_image(
    path: Path, checkpoint: Path = CHECKPOINT, backbone: str = "resnet50"
) -> dict:
    """Grade a single mammogram file. Returns the posterior and the decoded grade."""
    from skimage.io import imread

    model = load_classifier(checkpoint, backbone=backbone)
    model.eval()

    image = imread(path).astype(np.float32)
    with torch.no_grad():
        probabilities = torch.softmax(model(to_model_input(image)), dim=1)[0].numpy()

    index = int(probabilities.argmax())
    return {
        "path": str(path),
        "grade": INT_TO_DENSITY[index],
        "confidence": float(probabilities[index]),
        "expected_grade": float(probabilities @ np.arange(NUM_CLASSES)),
        "posterior": {INT_TO_DENSITY[i]: float(p) for i, p in enumerate(probabilities)},
    }

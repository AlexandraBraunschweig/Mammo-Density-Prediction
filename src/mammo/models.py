"""The classifier: an ImageNet backbone with a new head, plus its inference variants.

Three things are worth knowing about this model:

* the head is a dropout layer and a single linear layer, so the penultimate activations
  are a genuine linear-probe target and the saved predictions can be reconstructed
  exactly from the saved embeddings;
* the loss uses label smoothing, which is why the trained model turns out to be well
  calibrated without any post-hoc temperature scaling;
* the same class serves training, test-time augmentation and feature extraction, so
  there is no second implementation to drift out of sync.
"""

from __future__ import annotations

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.v2 as T
from torchmetrics.functional import auroc
from torchvision import models

from .config import NUM_CLASSES, SUPPORTED_BACKBONES

#: Where the classifier head lives on each family, and how to replace it.
_HEADS = {
    "resnet": ("fc", lambda m: m.fc.in_features),
    "densenet": ("classifier", lambda m: m.classifier.in_features),
    "efficientnet": ("classifier.1", lambda m: m.classifier[1].in_features),
    "mobilenet": ("classifier.3", lambda m: m.classifier[3].in_features),
}


def _family(name: str) -> str:
    for family in _HEADS:
        if name.startswith(family):
            return family
    raise ValueError(f"unsupported backbone: {name}")


def build_backbone(
    name: str = "resnet50",
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.4,
    freeze: bool = False,
    pretrained: bool = True,
) -> nn.Module:
    """An ImageNet-pretrained backbone with the classifier replaced."""
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(f"unsupported backbone: {name} (see config.SUPPORTED_BACKBONES)")

    weights = "DEFAULT" if pretrained else None
    model = getattr(models, name)(weights=weights)

    if freeze:
        for parameter in model.parameters():
            parameter.requires_grad = False

    family = _family(name)
    attribute, in_features = _HEADS[family]
    features = in_features(model)
    head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, num_classes))

    if family == "resnet":
        model.fc = head
    elif family == "densenet":
        model.classifier = head
    else:  # efficientnet / mobilenet keep a Sequential classifier
        index = int(attribute.split(".")[1])
        model.classifier[index] = head

    return model


def replace_head_with_identity(model: nn.Module, backbone: str) -> None:
    """Strip the classifier so a forward pass returns the penultimate embedding."""
    family = _family(backbone)
    if family == "resnet":
        model.fc = nn.Identity()
    elif family == "densenet":
        model.classifier = nn.Identity()
    else:
        index = int(_HEADS[family][0].split(".")[1])
        model.classifier[index] = nn.Identity()


class DensityClassifier(pl.LightningModule):
    """Four-way BI-RADS density classifier."""

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = NUM_CLASSES,
        learning_rate: float = 5e-5,
        dropout: float = 0.4,
        freeze_backbone: bool = False,
        label_smoothing: float = 0.1,
        lr_step_size: int = 10,
        lr_gamma: float = 0.5,
        pretrained: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.backbone_name = backbone
        self.model = build_backbone(backbone, num_classes, dropout, freeze_backbone, pretrained)
        self._epoch_cache: dict[str, dict[str, list]] = {}
        for stage in ("train", "val", "test"):
            self._reset_buffers(stage)

    # -- plumbing ----------------------------------------------------------------------

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.hparams.lr_step_size, gamma=self.hparams.lr_gamma
        )
        return [optimizer], [scheduler]

    def _reset_buffers(self, stage: str = "test"):
        # One buffer per stage: Lightning runs the validation loop *inside* the training
        # epoch, so a single shared buffer would be cleared before on_train_epoch_end.
        self._epoch_cache[stage] = {
            "predictions": [],
            "targets": [],
            "study_ids": [],
            "image_ids": [],
        }

    def _collect(self, stage: str, predictions, batch=None):
        buffer = self._epoch_cache[stage]
        buffer["predictions"].append(predictions.detach().cpu())
        buffer["targets"].append(batch["label"].detach().cpu())
        if stage == "test":
            buffer["study_ids"].append(batch["study_id"].detach().cpu())
            buffer["image_ids"].append(batch["image_id"].detach().cpu())

    def _step(self, batch):
        logits = self.forward(batch["image"])
        loss = F.cross_entropy(
            logits, batch["label"], label_smoothing=self.hparams.label_smoothing
        )
        return loss, torch.softmax(logits, dim=1), batch["label"]

    def _log_epoch_auc(self, stage: str):
        buffer = self._epoch_cache[stage]
        if not buffer["predictions"]:
            return
        predictions = torch.cat(buffer["predictions"])
        targets = torch.cat(buffer["targets"])
        self.log(
            f"{stage}_auc",
            auroc(predictions, targets, num_classes=self.num_classes,
                  average="macro", task="multiclass"),
        )

    # -- training ----------------------------------------------------------------------

    def on_train_epoch_start(self):
        self._reset_buffers("train")

    def training_step(self, batch, batch_idx):
        loss, predictions, targets = self._step(batch)
        self.log("train_loss", loss, batch_size=len(targets))
        self._collect("train", predictions, batch)
        if batch_idx == 0 and self.logger is not None:
            grid = torchvision.utils.make_grid(
                batch["image"][:4].detach().cpu(), nrow=2, normalize=True
            )
            self.logger.experiment.add_image("augmented_batch", grid, self.global_step)
        return loss

    def on_train_epoch_end(self):
        self._log_epoch_auc("train")
        self._reset_buffers("train")

    # -- validation --------------------------------------------------------------------

    def on_validation_epoch_start(self):
        self._reset_buffers("val")

    def validation_step(self, batch, batch_idx):
        loss, predictions, targets = self._step(batch)
        self.log("val_loss", loss, batch_size=len(targets))
        self._collect("val", predictions, batch)

    def on_validation_epoch_end(self):
        self._log_epoch_auc("val")

    # -- test --------------------------------------------------------------------------

    def on_test_epoch_start(self):
        self._reset_buffers("test")

    def test_step(self, batch, batch_idx):
        loss, predictions, targets = self._step(batch)
        self.log("test_loss", loss, batch_size=len(targets))
        self._collect("test", predictions, batch)

    def on_test_epoch_end(self):
        self._log_epoch_auc("test")

    # -- results -----------------------------------------------------------------------

    def collected(self) -> dict[str, torch.Tensor]:
        """Concatenate whatever the last test pass gathered."""
        buffer = self._epoch_cache["test"]
        return {key: torch.cat(values) for key, values in buffer.items() if values}


class TTAClassifier(DensityClassifier):
    """Averages the posterior over several mild augmentations of each image.

    Cheap variance reduction: the transforms stay inside the range the model saw during
    training, so nothing shifts the distribution.
    """

    def __init__(self, *args, n_augmentations: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_augmentations = n_augmentations
        self.tta = T.Compose(
            [T.RandomHorizontalFlip(p=0.5), T.RandomAffine(degrees=5, translate=(0.02, 0.02))]
        )

    def test_step(self, batch, batch_idx):
        stacked = torch.stack(
            [
                torch.softmax(self.forward(self.tta(batch["image"])), dim=1)
                for _ in range(self.n_augmentations)
            ]
        )
        predictions = stacked.mean(dim=0)
        loss = F.nll_loss(torch.log(predictions + 1e-8), batch["label"])
        self.log("test_loss", loss, batch_size=len(batch["label"]))
        self._collect("test", predictions, batch)


class EmbeddingExtractor(DensityClassifier):
    """Returns penultimate features instead of class scores."""

    def on_test_epoch_start(self):
        replace_head_with_identity(self.model, self.backbone_name)
        self._reset_buffers("test")
        self.embeddings = []

    def test_step(self, batch, batch_idx):
        self.embeddings.append(self.forward(batch["image"]).detach().cpu())
        buffer = self._epoch_cache["test"]
        buffer["targets"].append(batch["label"].detach().cpu())
        buffer["study_ids"].append(batch["study_id"].detach().cpu())
        buffer["image_ids"].append(batch["image_id"].detach().cpu())

    def on_test_epoch_end(self):  # no AUC to log without a classifier head
        pass

    def collected(self) -> dict[str, torch.Tensor]:
        buffer = self._epoch_cache["test"]
        return {
            "embeddings": torch.cat(self.embeddings),
            **{key: torch.cat(values) for key, values in buffer.items() if values},
        }


def load_classifier(checkpoint, backbone: str = "resnet50", **kwargs) -> DensityClassifier:
    """Load a trained classifier from a Lightning checkpoint onto the CPU."""
    return DensityClassifier.load_from_checkpoint(
        checkpoint, map_location="cpu", backbone=backbone, pretrained=False, **kwargs
    )


def load_head_weights(checkpoint) -> tuple:
    """The final linear layer's weight and bias, straight out of a checkpoint.

    Used to verify that saved embeddings reproduce saved predictions.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    candidates = [
        key
        for key, value in state.items()
        if key.endswith(".weight") and value.ndim == 2 and value.shape[0] == NUM_CLASSES
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one classifier weight, found {candidates}")
    key = candidates[0]
    return state[key].numpy(), state[key.replace(".weight", ".bias")].numpy()

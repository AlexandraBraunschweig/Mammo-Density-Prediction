"""Training a single backbone, and sweeping several to pick one.

Checkpointing is deliberately resumable: a sweep over three backbones takes hours, and
losing it to a disconnected session once is enough.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger

from .config import CHECKPOINT, RUN_DIR, TrainConfig
from .dataset import MammogramDataModule
from .models import DensityClassifier


def train_backbone(
    config: TrainConfig,
    data: MammogramDataModule | None = None,
    output_dir: Path = RUN_DIR,
    resume: bool = True,
    fast_dev_run: bool = False,
) -> dict:
    """Fine-tune one backbone, keeping the checkpoint with the best validation AUC."""
    pl.seed_everything(config.seed, workers=True)

    data = data or MammogramDataModule(
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        cache_gib=config.cache_gib,
    )

    checkpoint_dir = output_dir / config.backbone
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = DensityClassifier(
        backbone=config.backbone,
        learning_rate=config.learning_rate,
        dropout=config.dropout,
        freeze_backbone=config.freeze_backbone,
        label_smoothing=config.label_smoothing,
        lr_step_size=config.lr_step_size,
        lr_gamma=config.lr_gamma,
    )

    checkpointer = ModelCheckpoint(
        dirpath=checkpoint_dir,
        monitor="val_auc",
        mode="max",
        filename=f"{config.backbone}-{{epoch}}-{{val_auc:.3f}}",
        save_last=True,
    )
    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator="auto",
        devices=1,
        fast_dev_run=fast_dev_run,
        logger=TensorBoardLogger(save_dir=str(output_dir), name="logs"),
        callbacks=[
            checkpointer,
            EarlyStopping(monitor="val_auc", mode="max", patience=config.early_stopping_patience),
            TQDMProgressBar(refresh_rate=10),
        ],
    )

    last = checkpoint_dir / "last.ckpt"
    trainer.fit(
        model=model,
        datamodule=data,
        ckpt_path=str(last) if resume and last.exists() and not fast_dev_run else None,
    )

    if fast_dev_run:
        return {"backbone": config.backbone, "val_auc": None, "checkpoint": None}

    scores = trainer.validate(model=model, datamodule=data, ckpt_path="best")
    result = {
        "backbone": config.backbone,
        "val_auc": float(scores[0]["val_auc"]),
        "checkpoint": checkpointer.best_model_path,
        "config": config.as_dict(),
    }
    (checkpoint_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def sweep(
    backbones: list[str],
    config: TrainConfig,
    output_dir: Path = RUN_DIR,
    promote_to: Path = CHECKPOINT,
    fast_dev_run: bool = False,
) -> list[dict]:
    """Train each backbone in turn and promote the best validation AUC."""
    data = MammogramDataModule(
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        cache_gib=config.cache_gib,
    )
    print(data.summary().to_string(index=False))

    results = []
    for backbone in backbones:
        print(f"\n=== training {backbone} ===")
        run_config = TrainConfig(**{**config.as_dict(), "backbone": backbone})
        results.append(
            train_backbone(
                run_config, data=data, output_dir=output_dir, fast_dev_run=fast_dev_run
            )
        )

    scored = [r for r in results if r.get("val_auc") is not None]
    if scored:
        best = max(scored, key=lambda r: r["val_auc"])
        promote_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best["checkpoint"], promote_to)
        print(
            f"\nbest: {best['backbone']} (val AUC {best['val_auc']:.4f})"
            f"\npromoted -> {promote_to}"
        )
    return results

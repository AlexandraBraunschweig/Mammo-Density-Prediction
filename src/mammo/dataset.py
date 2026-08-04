"""Dataset and data module for the RSNA screening mammography subsample.

The augmentation pipeline is the part worth reading. Photometric transforms push the
network toward structure rather than absolute brightness, which matters because
windowing differs between devices. Geometric transforms are deliberately asymmetric:
horizontal flips are fine because left and right breasts are mirror images, vertical
flips are not, because a mammogram has a fixed orientation (the pectoral muscle sits at
the top of an MLO view). The elastic transform is there because breast tissue is
genuinely deformed by the compression paddle, differently at every visit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

from .config import DENSITY_TO_INT, IMAGE_DIR, IMAGE_SIZE, INTENSITY_SCALE, META_CSV
from .imaging import segment

SPLITS = ("training", "validation", "test")


def build_photometric_augmentation() -> T.Compose:
    return T.Compose(
        [
            # Brightness and contrast vary between devices; make the network ignore it.
            T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2)], p=0.5),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
            T.RandomApply([T.GaussianNoise(mean=0.0, sigma=0.1)], p=0.5),
            # Occlusion: the grade should survive part of the breast being hidden.
            T.RandomErasing(p=0.5, scale=(0.02, 0.1), ratio=(0.5, 2.0), value=0),
        ]
    )


def build_geometric_augmentation(image_size: tuple[int, int]) -> T.Compose:
    height, width = image_size
    return T.Compose(
        [
            T.Resize(size=image_size),
            # Horizontal only: a vertical flip would put the pectoral muscle at the
            # bottom, an orientation that never occurs in screening.
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(degrees=0, translate=(15.0 / width, 15.0 / height)),
            T.RandomAffine(degrees=0, shear=(-15, 15, -15, 15)),
            T.RandomAffine(degrees=(-25, 25)),
            # Compression deforms the tissue differently at every visit.
            T.RandomApply([T.ElasticTransform(alpha=50.0, sigma=5.0)], p=0.25),
        ]
    )


class MammogramDataset(Dataset):
    """Segmented, intensity-scaled mammograms with their density grade.

    Images are scaled by a fixed constant rather than per-image statistics, so absolute
    brightness stays comparable across the dataset.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        image_size: tuple[int, int] = IMAGE_SIZE,
        augment: bool = False,
        cache_gib: float = 0.0,
    ):
        self.augment = augment
        self.image_size = image_size
        self.photometric = build_photometric_augmentation()
        self.geometric = build_geometric_augmentation(image_size)

        self.image_paths = data["img_path"].to_numpy()
        self.study_ids = data["study_id"].to_numpy()
        self.image_ids = data["image_id"].to_numpy()
        self.labels = data["label"].to_numpy()

        self.cache = None
        if cache_gib > 0:
            from stocaching import SharedCache

            self.cache = SharedCache(
                size_limit_gib=cache_gib,
                dataset_len=len(self.labels),
                data_dims=(1, image_size[0], image_size[1]),
                dtype=torch.float32,
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        image = self.cache.get_slot(index) if self.cache is not None else None

        if image is None:
            from skimage.io import imread

            raw = imread(self.image_paths[index]).astype(np.float32)
            image = torch.from_numpy(segment(raw)).unsqueeze(0)
            if self.cache is not None:
                self.cache.set_slot(index, image, allow_overwrite=True)

        image = image / INTENSITY_SCALE
        if self.augment:
            image = self.geometric(self.photometric(image))

        return {
            "image": image.repeat(3, 1, 1),  # ImageNet backbones expect three channels
            "label": self.labels[index],
            "study_id": self.study_ids[index],
            "image_id": self.image_ids[index],
        }

    def get_labels(self):
        """Required by ``ImbalancedDatasetSampler``."""
        return self.labels


class MammogramDataModule(pl.LightningDataModule):
    """Train/validation/test splits, using the patient-wise split shipped with the data."""

    def __init__(
        self,
        csv_file=META_CSV,
        image_dir=IMAGE_DIR,
        image_size: tuple[int, int] = IMAGE_SIZE,
        batch_size: int = 256,
        num_workers: int = 4,
        cache_gib: float = 0.0,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers

        data = pd.read_csv(csv_file)
        data["img_path"] = [
            str(image_dir / str(study) / f"{image}.png")
            for study, image in zip(data["study_id"], data["image_id"])
        ]
        data["label"] = data["density"].map(DENSITY_TO_INT)
        self.data = data

        self.sets = {
            split: MammogramDataset(
                data[data["split"] == split],
                image_size=image_size,
                augment=(split == "training"),
                cache_gib=cache_gib if split == "training" else 0.0,
            )
            for split in SPLITS
        }

    def summary(self) -> pd.DataFrame:
        rows = []
        for split, dataset in self.sets.items():
            counts = np.bincount(dataset.get_labels(), minlength=4)
            rows.append(
                {
                    "split": split,
                    "images": len(dataset),
                    **{
                        f"{name}_%": round(100 * counts[i] / max(len(dataset), 1), 2)
                        for i, name in enumerate("ABCD")
                    },
                }
            )
        return pd.DataFrame(rows)

    def train_dataloader(self) -> DataLoader:
        # The class distribution is roughly 8:1 between B and D; sample to balance it.
        from torchsampler import ImbalancedDatasetSampler

        return DataLoader(
            self.sets["training"],
            batch_size=self.batch_size,
            sampler=ImbalancedDatasetSampler(self.sets["training"]),
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.sets["validation"],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.sets["test"],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

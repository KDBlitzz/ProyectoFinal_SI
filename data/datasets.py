"""Shared EuroSAT Dataset and DataLoader utilities."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, get_worker_info


SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 0
CLASS_NAMES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MANIFEST_FIELDS = {
    "ruta",
    "modalidad",
    "split",
    "ground_truth",
}

ImageSize: TypeAlias = int | tuple[int, int] | None
Normalization: TypeAlias = tuple[tuple[float, float, float], tuple[float, float, float]] | None
EuroSATLoaders: TypeAlias = dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]


def _project_root(root: Path | str | None) -> Path:
    if root is None:
        return Path(__file__).resolve().parents[1]
    return Path(root).resolve()


def _read_split_rows(root: Path, split: str) -> list[dict[str, str]]:
    manifest_path = root / "data" / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"EuroSAT manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest:
        reader = csv.DictReader(manifest)
        if reader.fieldnames is None or not MANIFEST_FIELDS.issubset(reader.fieldnames):
            expected = ", ".join(sorted(MANIFEST_FIELDS))
            raise ValueError(f"{manifest_path} must include these columns: {expected}")
        image_rows = [row for row in reader if row["modalidad"] == "imagen"]

    seen_paths: set[str] = set()
    for row in image_rows:
        normalized_path = row["ruta"].replace("\\", "/").casefold()
        if normalized_path in seen_paths:
            raise ValueError(f"Duplicate EuroSAT image path in manifest: {row['ruta']}")
        seen_paths.add(normalized_path)

    rows = [row for row in image_rows if row["split"] == split]

    if not rows:
        raise ValueError(f"No EuroSAT image rows were found for split '{split}'.")
    return rows


class EuroSATDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load one manifest split as ``(RGB image tensor, class index)`` samples."""

    def __init__(
        self,
        root: Path | str | None = None,
        split: str = "train",
        image_size: ImageSize = None,
        augment: bool = False,
        normalization: Normalization = None,
        seed: int = SEED,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'.")
        if augment and split != "train":
            raise ValueError("Data augmentation is allowed only for the train split.")
        if isinstance(image_size, int) and image_size <= 0:
            raise ValueError("image_size must be positive.")
        if isinstance(image_size, tuple) and (
            len(image_size) != 2 or any(dimension <= 0 for dimension in image_size)
        ):
            raise ValueError("image_size tuple must contain two positive dimensions.")
        if normalization is not None and any(
            std <= 0 for std in normalization[1]
        ):
            raise ValueError("Normalization standard deviations must be positive.")

        self.root = _project_root(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.normalization = normalization
        self._rng = random.Random(seed)
        self._worker_id: int | None = None
        self._rows = _read_split_rows(self.root, split)

        self._samples: list[tuple[Path, int]] = []
        for row in self._rows:
            label = row["ground_truth"]
            if label not in CLASS_TO_INDEX:
                raise ValueError(f"Unknown EuroSAT class '{label}' in manifest.")

            image_path = (self.root / Path(row["ruta"])).resolve()
            if not image_path.is_relative_to(self.root):
                raise ValueError(f"Image path escapes the project root: {row['ruta']}")
            if not image_path.is_file():
                raise FileNotFoundError(f"EuroSAT image listed in manifest is missing: {image_path}")

            self._samples.append((image_path, CLASS_TO_INDEX[label]))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, target = self._samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if self.image_size is not None:
            height, width = (
                (self.image_size, self.image_size)
                if isinstance(self.image_size, int)
                else self.image_size
            )
            image = image.resize((width, height), Image.Resampling.BILINEAR)

        if self.augment:
            rng = self._get_rng()
            if rng.random() < 0.5:
                image = ImageOps.mirror(image)
            if rng.random() < 0.5:
                image = ImageOps.flip(image)
            image = image.rotate(90 * rng.randrange(4))

        pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
        image_tensor = torch.from_numpy(pixels).permute(2, 0, 1)

        if self.normalization is not None:
            mean, std = self.normalization
            mean_tensor = torch.tensor(mean, dtype=image_tensor.dtype).view(3, 1, 1)
            std_tensor = torch.tensor(std, dtype=image_tensor.dtype).view(3, 1, 1)
            image_tensor = (image_tensor - mean_tensor) / std_tensor

        return image_tensor, torch.tensor(target, dtype=torch.long)

    def _get_rng(self) -> random.Random:
        worker_info = get_worker_info()
        if worker_info is not None and worker_info.id != self._worker_id:
            self._rng = random.Random(torch.initial_seed())
            self._worker_id = worker_info.id
        return self._rng


def build_eurosat_datasets(
    root: Path | str | None = None,
    image_size: ImageSize = 128,
    augment_train: bool = True,
    normalization: Normalization = None,
    seed: int = SEED,
) -> dict[str, EuroSATDataset]:
    """Build train, validation, and sealed test datasets from the shared manifest."""
    project_root = _project_root(root)
    return {
        split: EuroSATDataset(
            root=project_root,
            split=split,
            image_size=image_size,
            augment=augment_train and split == "train",
            normalization=normalization,
            seed=seed,
        )
        for split in ("train", "val", "test")
    }


def build_eurosat_dataloaders(
    root: Path | str | None = None,
    batch_size: int = BATCH_SIZE,
    image_size: ImageSize = 128,
    augment_train: bool = True,
    normalization: Normalization = None,
    num_workers: int = NUM_WORKERS,
    seed: int = SEED,
) -> EuroSATLoaders:
    """Build reproducible loaders; shuffle only training data."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    datasets = build_eurosat_datasets(
        root=root,
        image_size=image_size,
        augment_train=augment_train,
        normalization=normalization,
        seed=seed,
    )
    loaders: EuroSATLoaders = {}
    for split, dataset in datasets.items():
        generator = torch.Generator()
        generator.manual_seed(seed)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            generator=generator,
        )
    return loaders


def imagenet_normalization() -> Normalization:
    """Return ImageNet channel statistics for transfer-learning models."""
    return IMAGENET_MEAN, IMAGENET_STD

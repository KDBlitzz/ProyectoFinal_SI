import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from data.datasets import (
    CLASS_NAMES,
    EuroSATDataset,
    build_eurosat_dataloaders,
    imagenet_normalization,
)


class EuroSATDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.image_paths = {}
        for split in ("train", "val", "test"):
            image_path = self.root / "data" / "vision" / split / "Forest" / f"{split}.jpg"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (64, 64), color=(255, 128, 0)).save(image_path)
            self.image_paths[split] = image_path

        manifest_path = self.root / "data" / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as manifest:
            writer = csv.DictWriter(
                manifest,
                fieldnames=(
                    "ruta",
                    "modalidad",
                    "split",
                    "tamano_kb",
                    "fuente_open_data",
                    "licencia",
                    "ground_truth",
                ),
            )
            writer.writeheader()
            for split, image_path in self.image_paths.items():
                writer.writerow(
                    {
                        "ruta": image_path.relative_to(self.root).as_posix(),
                        "modalidad": "imagen",
                        "split": split,
                        "tamano_kb": "1",
                        "fuente_open_data": "test fixture",
                        "licencia": "MIT",
                        "ground_truth": "Forest",
                    }
                )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_builds_loaders_with_shared_labels_and_split_specific_augmentation(self):
        loaders = build_eurosat_dataloaders(
            root=self.root,
            batch_size=1,
            image_size=None,
            augment_train=False,
        )

        self.assertEqual(set(loaders), {"train", "val", "test"})
        self.assertIsInstance(loaders["train"].sampler, RandomSampler)
        for split in ("val", "test"):
            self.assertIsInstance(loaders[split].sampler, SequentialSampler)

        images, labels = next(iter(loaders["test"]))
        self.assertEqual(images.shape, (1, 3, 64, 64))
        self.assertEqual(images.dtype, torch.float32)
        self.assertTrue(torch.all(images >= 0) and torch.all(images <= 1))
        self.assertEqual(labels.tolist(), [CLASS_NAMES.index("Forest")])
        self.assertEqual(labels.dtype, torch.long)

    def test_supports_transfer_normalization_and_non_square_resize(self):
        dataset = EuroSATDataset(
            root=self.root,
            split="val",
            image_size=(80, 120),
            normalization=imagenet_normalization(),
        )

        image, label = dataset[0]
        self.assertEqual(image.shape, (3, 80, 120))
        self.assertEqual(label.item(), CLASS_NAMES.index("Forest"))
        self.assertAlmostEqual(float(image[0, 0, 0]), (1.0 - 0.485) / 0.229, places=5)

    def test_augmentation_is_rejected_outside_training_split(self):
        with self.assertRaisesRegex(ValueError, "only for the train split"):
            EuroSATDataset(root=self.root, split="test", augment=True)

    def test_rejects_an_image_assigned_to_multiple_splits(self):
        manifest_path = self.root / "data" / "manifest.csv"
        with manifest_path.open("a", encoding="utf-8", newline="") as manifest:
            writer = csv.DictWriter(
                manifest,
                fieldnames=(
                    "ruta",
                    "modalidad",
                    "split",
                    "tamano_kb",
                    "fuente_open_data",
                    "licencia",
                    "ground_truth",
                ),
            )
            writer.writerow(
                {
                    "ruta": self.image_paths["train"].relative_to(self.root).as_posix(),
                    "modalidad": "imagen",
                    "split": "val",
                    "tamano_kb": "1",
                    "fuente_open_data": "test fixture",
                    "licencia": "MIT",
                    "ground_truth": "Forest",
                }
            )

        with self.assertRaisesRegex(ValueError, "Duplicate EuroSAT image path"):
            EuroSATDataset(root=self.root, split="train")


if __name__ == "__main__":
    unittest.main()

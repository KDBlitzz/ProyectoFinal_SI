import csv
import tempfile
import unittest
import zipfile
from pathlib import Path

from data.get_data import (
    EUROSAT_CLASSES,
    SAMPLES_PER_CLASS,
    PartitionMismatchError,
    prepare_eurosat,
)


class PrepareEuroSATTests(unittest.TestCase):
    def test_creates_balanced_splits_and_preserves_other_modalities(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "eurosat.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for class_name in EUROSAT_CLASSES:
                    for index in range(5):
                        archive.writestr(
                            f"EuroSAT_RGB/{class_name}/{class_name}_{index}.jpg",
                            f"{class_name}-{index}".encode(),
                        )

            manifest_path = root / "data" / "manifest.csv"
            manifest_path.parent.mkdir(parents=True)
            with manifest_path.open("w", encoding="utf-8", newline="") as manifest:
                writer = csv.DictWriter(
                    manifest,
                    fieldnames=[
                        "ruta",
                        "modalidad",
                        "split",
                        "tamano_kb",
                        "fuente_open_data",
                        "licencia",
                        "ground_truth",
                        "region",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "ruta": "data/vision/images/old.jpg",
                        "modalidad": "imagen",
                        "split": "train",
                        "tamano_kb": "1",
                        "fuente_open_data": "old",
                        "licencia": "MIT",
                        "ground_truth": "Forest",
                        "region": "",
                    }
                )
                writer.writerow(
                    {
                        "ruta": "data/sequences/day_001.csv",
                        "modalidad": "serie_temporal",
                        "split": "train",
                        "tamano_kb": "2",
                        "fuente_open_data": "Open-Meteo",
                        "licencia": "CC BY 4.0",
                        "ground_truth": "fire",
                        "region": "Bejaia",
                    }
                )
            obsolete_image = root / "data" / "vision" / "images" / "old.jpg"
            obsolete_image.parent.mkdir(parents=True)
            obsolete_image.write_bytes(b"old")

            counts = prepare_eurosat(root, archive_path, samples_per_class=5, seed=42, force=True)

            self.assertEqual(counts, {"train": 30, "val": 10, "test": 10})
            self.assertFalse(obsolete_image.exists())
            with manifest_path.open(encoding="utf-8", newline="") as manifest:
                rows = list(csv.DictReader(manifest))

            self.assertEqual(len(rows), 51)
            self.assertEqual(rows[0]["modalidad"], "serie_temporal")
            self.assertEqual(rows[0]["region"], "Bejaia")
            image_rows = [row for row in rows if row["modalidad"] == "imagen"]
            self.assertEqual(len(image_rows), 50)
            for class_name in EUROSAT_CLASSES:
                class_rows = [row for row in image_rows if row["ground_truth"] == class_name]
                self.assertEqual(
                    {split: sum(row["split"] == split for row in class_rows) for split in counts},
                    {"train": 3, "val": 1, "test": 1},
                )
                for row in class_rows:
                    self.assertEqual(row["fuente_open_data"], "EuroSAT RGB, Zenodo record 7711810")
                    self.assertEqual(row["licencia"], "MIT")
                    self.assertTrue((root / row["ruta"]).is_file())

    def _archive(self, root: Path, per_class: int) -> Path:
        archive_path = root / "eurosat.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for class_name in EUROSAT_CLASSES:
                for index in range(per_class):
                    archive.writestr(
                        f"EuroSAT_RGB/{class_name}/{class_name}_{index}.jpg",
                        f"{class_name}-{index}".encode(),
                    )
        return archive_path

    def test_default_size_does_not_depend_on_hardware(self):
        self.assertEqual(SAMPLES_PER_CLASS, 300)
        self.assertEqual(prepare_eurosat.__defaults__[0], SAMPLES_PER_CLASS)

    def test_same_request_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = self._archive(root, 12)
            prepare_eurosat(root, archive_path, samples_per_class=10, seed=42)
            manifest_path = root / "data" / "manifest.csv"
            first = manifest_path.read_text(encoding="utf-8")
            prepare_eurosat(root, archive_path, samples_per_class=10, seed=42)
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), first)

    def test_refuses_to_replace_existing_partition(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = self._archive(root, 12)
            prepare_eurosat(root, archive_path, samples_per_class=10, seed=42)
            manifest_path = root / "data" / "manifest.csv"
            before = manifest_path.read_text(encoding="utf-8")
            images_before = sorted(p.name for p in (root / "data" / "vision").rglob("*.jpg"))

            with self.assertRaises(PartitionMismatchError):
                prepare_eurosat(root, archive_path, samples_per_class=5, seed=42)
            with self.assertRaises(PartitionMismatchError):
                prepare_eurosat(root, archive_path, samples_per_class=10, seed=7)

            self.assertEqual(manifest_path.read_text(encoding="utf-8"), before)
            self.assertEqual(
                sorted(p.name for p in (root / "data" / "vision").rglob("*.jpg")), images_before
            )

            counts = prepare_eurosat(root, archive_path, samples_per_class=5, seed=42, force=True)
            self.assertEqual(counts, {"train": 30, "val": 10, "test": 10})
            self.assertEqual(len(list((root / "data" / "vision").rglob("*.jpg"))), 50)

    def test_rejects_too_small_sample(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "eurosat.zip"
            archive_path.touch()
            with self.assertRaisesRegex(ValueError, "at least 5"):
                prepare_eurosat(root, archive_path, samples_per_class=4)


if __name__ == "__main__":
    unittest.main()

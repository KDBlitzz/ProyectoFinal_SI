"""Download and prepare a balanced EuroSAT RGB subset for the project."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable


SEED = 42
# Tamano fijo del subconjunto: el mismo en cualquier maquina (CPU o GPU), para que
# todo el equipo entrene y evalue con exactamente las mismas imagenes.
# 300 por clase -> 180 train / 60 val / 60 test por clase (3 000 imagenes en total).
SAMPLES_PER_CLASS = 300
EUROSAT_CLASSES = (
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
SOURCE = "EuroSAT RGB, Zenodo record 7711810"
LICENSE = "MIT"
ARCHIVE_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
ARCHIVE_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
MANIFEST_FIELDS = (
    "ruta",
    "modalidad",
    "split",
    "tamano_kb",
    "fuente_open_data",
    "licencia",
    "ground_truth",
)
SPLITS = ("train", "val", "test")


def _download_archive(cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file() and _md5(cache_path) == ARCHIVE_MD5:
        return cache_path

    cache_path.unlink(missing_ok=True)
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".part")
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
            with temporary_path.open("wb") as destination:
                shutil.copyfileobj(response, destination)
        if _md5(temporary_path) != ARCHIVE_MD5:
            raise ValueError("EuroSAT archive checksum does not match the Zenodo record.")
        with zipfile.ZipFile(temporary_path) as archive:
            bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"EuroSAT archive contains a corrupt member: {bad_member}")
        temporary_path.replace(cache_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return cache_path


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        return [], list(MANIFEST_FIELDS)

    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(MANIFEST_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain these columns: {', '.join(MANIFEST_FIELDS)}")
        extra_fields = [field for field in reader.fieldnames if field not in MANIFEST_FIELDS]
        rows = [dict(row) for row in reader]
    return rows, [*MANIFEST_FIELDS, *extra_fields]


def _image_members(archive: zipfile.ZipFile) -> dict[str, list[zipfile.ZipInfo]]:
    members: dict[str, list[zipfile.ZipInfo]] = {name: [] for name in EUROSAT_CLASSES}
    for info in archive.infolist():
        if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        class_name = PurePosixPath(info.filename).parent.name
        if class_name in members:
            members[class_name].append(info)

    missing = [name for name, entries in members.items() if not entries]
    if missing:
        raise ValueError(f"Archive is missing EuroSAT classes: {', '.join(missing)}")
    return members


def _split_class_samples(
    samples: Iterable[zipfile.ZipInfo], count: int, rng: random.Random
) -> dict[str, list[zipfile.ZipInfo]]:
    candidates = sorted(samples, key=lambda item: item.filename)
    if len(candidates) < count:
        raise ValueError(f"Requested {count} images per class, but only found {len(candidates)}.")

    selected = rng.sample(candidates, count)
    rng.shuffle(selected)
    train_end = int(count * 0.6)
    val_end = train_end + int(count * 0.2)
    groups = {
        "train": selected[:train_end],
        "val": selected[train_end:val_end],
        "test": selected[val_end:],
    }
    if any(not groups[split] for split in SPLITS):
        raise ValueError("At least five images per class are needed to populate every split.")
    return groups


def _write_manifest(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        writer = csv.DictWriter(temporary, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def _remove_obsolete_images(
    root: Path, old_rows: list[dict[str, str]], new_paths: set[str]
) -> None:
    generated_root = (root / "data" / "vision" / "images").resolve()
    for row in old_rows:
        if row.get("modalidad") != "imagen" or row.get("ruta") in new_paths:
            continue
        old_path = (root / row["ruta"]).resolve()
        if old_path.is_relative_to(generated_root) and old_path.is_file():
            old_path.unlink()


class PartitionMismatchError(RuntimeError):
    """The requested subset differs from the partition already in the manifest."""


def prepare_eurosat(
    root: Path,
    archive_path: Path,
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = SEED,
    force: bool = False,
) -> dict[str, int]:
    """Extract the balanced subset and write its rows to the manifest.

    The manifest is the team's contract: once it lists a partition, running this
    again with another size or seed would silently give every teammate different
    data. So a different selection is refused unless ``force`` is True.
    """
    if samples_per_class < 5:
        raise ValueError("samples_per_class must be at least 5.")

    root = root.resolve()
    vision_root = root / "data" / "vision" / "images"
    manifest_path = root / "data" / "manifest.csv"
    old_rows, manifest_fields = _read_manifest(manifest_path)
    old_non_image_rows = [row for row in old_rows if row.get("modalidad") != "imagen"]

    rng = random.Random(seed)
    new_rows: list[dict[str, str]] = []
    split_counts = {split: 0 for split in SPLITS}
    new_paths: set[str] = set()

    with zipfile.ZipFile(archive_path) as archive:
        members_by_class = _image_members(archive)
        # Step 1: decide the whole selection first, without touching the disk.
        selection: list[tuple[str, str, zipfile.ZipInfo, Path, str]] = []
        for class_name in EUROSAT_CLASSES:
            groups = _split_class_samples(members_by_class[class_name], samples_per_class, rng)
            for split in SPLITS:
                for info in groups[split]:
                    output_path = vision_root / split / class_name / PurePosixPath(info.filename).name
                    relative_path = output_path.relative_to(root).as_posix()
                    if relative_path in new_paths:
                        raise ValueError(f"Duplicate image path in EuroSAT archive: {relative_path}")
                    new_paths.add(relative_path)
                    selection.append((class_name, split, info, output_path, relative_path))

        # Step 2: refuse to replace a partition the team is already using.
        old_image_paths = {
            row["ruta"] for row in old_rows if row.get("modalidad") == "imagen"
        }
        if old_image_paths and old_image_paths != new_paths and not force:
            raise PartitionMismatchError(
                f"data/manifest.csv already lists {len(old_image_paths)} images and this run "
                f"would select a different set ({len(new_paths)} images, "
                f"{samples_per_class} per class, seed={seed}). Nothing was changed. "
                "Use --rehacer-particion only if the whole team agreed to replace the partition."
            )

        # Step 3: extract the images and build the manifest rows.
        for class_name, split, info, output_path, relative_path in selection:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, output_path.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            new_rows.append(
                {
                    "ruta": relative_path,
                    "modalidad": "imagen",
                    "split": split,
                    "tamano_kb": f"{info.file_size / 1024:.2f}",
                    "fuente_open_data": SOURCE,
                    "licencia": LICENSE,
                    "ground_truth": class_name,
                }
            )
            split_counts[split] += 1

    _remove_obsolete_images(root, old_rows, new_paths)
    rows = old_non_image_rows + new_rows
    _write_manifest(manifest_path, rows, manifest_fields)
    return split_counts


def _default_cache_path() -> Path:
    if sys.platform == "win32":
        cache_root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "monitor-ambiental-equipo2" / "EuroSAT_RGB.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root directory (defaults to the parent of data/).",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help=f"Balanced sample size per class (default: {SAMPLES_PER_CLASS} on every machine).",
    )
    parser.add_argument(
        "--rehacer-particion",
        action="store_true",
        help="Replace the partition already listed in the manifest. Only with team agreement.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Use an existing EuroSAT RGB ZIP instead of downloading it.",
    )
    args = parser.parse_args()

    sample_count = args.samples_per_class
    archive_path = args.archive or _download_archive(_default_cache_path())
    try:
        counts = prepare_eurosat(
            args.root, archive_path, sample_count, args.seed, force=args.rehacer_particion
        )
    except PartitionMismatchError as error:
        raise SystemExit(f"ERROR: {error}")
    print(
        f"EuroSAT prepared: {sum(counts.values())} images "
        f"({sample_count} per class), seed={args.seed}; "
        + ", ".join(f"{split}={counts[split]}" for split in SPLITS)
    )
    print(f"Manifest: {(args.root / 'data' / 'manifest.csv').resolve()}")


if __name__ == "__main__":
    main()

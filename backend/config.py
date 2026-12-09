"""Shared project settings for data and model services."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from data.datasets import BATCH_SIZE, CLASS_NAMES, NUM_WORKERS, SEED

__all__ = [
    "BATCH_SIZE",
    "CLASS_NAMES",
    "DATA_ROOT",
    "DEVICE",
    "EXPERIMENTS_ROOT",
    "FIGURES_ROOT",
    "IMG_SIZE_CNN",
    "MANIFEST_PATH",
    "MODELS_ROOT",
    "NUM_CLASSES",
    "NUM_WORKERS",
    "PROJECT_ROOT",
    "SEED",
    "SEQUENCE_DATA_ROOT",
    "VISION_DATA_ROOT",
    "fix_seed",
]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MANIFEST_PATH = DATA_ROOT / "manifest.csv"
VISION_DATA_ROOT = DATA_ROOT / "vision" / "images"
SEQUENCE_DATA_ROOT = DATA_ROOT / "sequences"
MODELS_ROOT = PROJECT_ROOT / "models"
EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"
FIGURES_ROOT = EXPERIMENTS_ROOT / "figures"
IMG_SIZE_CNN = 128
NUM_CLASSES = len(CLASS_NAMES)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def fix_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch for a reproducible experiment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

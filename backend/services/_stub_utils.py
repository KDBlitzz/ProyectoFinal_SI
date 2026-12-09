"""Utilidades compartidas por los stubs (se pueden borrar cuando todos sean reales)."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image


def image_seed(image: Image.Image) -> int:
    """Semilla estable derivada de los pixeles: misma imagen, mismo resultado."""
    digest = hashlib.md5(image.convert("RGB").tobytes()).hexdigest()
    return int(digest[:8], 16)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def fake_probabilities(image: Image.Image, class_names: tuple[str, ...], salt: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(image_seed(image) + salt)
    probs = softmax(rng.normal(0.0, 2.0, size=len(class_names)))
    return {name: float(p) for name, p in zip(class_names, probs)}

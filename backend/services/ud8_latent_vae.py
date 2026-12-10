"""Corrupción reproducible para los parches satelitales de UD8."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from backend.config import SEED


def corrupt_images(
    images: torch.Tensor,
    noise_std: float = 0.10,
    cloud_level: float = 0.30,
    seed: int = SEED,
) -> torch.Tensor:
    """Corrupción RGB en [0, 1] para tensores CHW o NCHW sin alterar el original.

    `cloud_level` controla la opacidad de las nubes entre 0 y 1. La semilla
    local genera el ruido y las máscaras en CPU, sin alterar el RNG global.
    """
    if images.ndim not in (3, 4) or images.shape[-3] != 3 or not images.is_floating_point():
        raise ValueError("Se espera un tensor RGB flotante con forma CHW o NCHW.")
    if not 0 <= noise_std <= 1 or not 0 <= cloud_level <= 1:
        raise ValueError("La desviación del ruido y el nivel de nubes deben estar en [0, 1].")
    if not images.numel():
        raise ValueError("Se requiere al menos un parche RGB con dimensiones positivas.")

    batch = images.unsqueeze(0) if images.ndim == 3 else images
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(batch.shape, generator=generator, device="cpu", dtype=torch.float32)
    cloud_grid = torch.rand(
        (len(batch), 1, 6, 6), generator=generator, device="cpu", dtype=torch.float32
    )
    cloud = F.interpolate(cloud_grid, size=batch.shape[-2:], mode="bicubic", align_corners=False)
    cloud = ((cloud - 0.42) / 0.58).clamp(0, 1).square()

    noisy = (batch + noise.to(batch) * noise_std).clamp(0, 1)
    corrupted = noisy.lerp(torch.ones_like(noisy), cloud.to(batch) * cloud_level)
    return corrupted.squeeze(0) if images.ndim == 3 else corrupted

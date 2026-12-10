"""Corrupción, autoencoders convolucionales e inferencia de UD8."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.nn import functional as F

from backend.config import SEED

PATCH_SIZE = 64
LATENT_DIM = 64
CONV_CHANNELS = (16, 32, 64)
FEATURE_SHAPE = (CONV_CHANNELS[-1], 8, 8)
FEATURES = FEATURE_SHAPE[0] * FEATURE_SHAPE[1] * FEATURE_SHAPE[2]
PSNR_MSE_FLOOR = 1e-12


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


class DenoisingAutoencoder(nn.Module):
    """Comprime un parche RGB de 64 × 64 y lo reconstruye desde un vector."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        first, second, third = CONV_CHANNELS
        self.encoder = nn.Sequential(
            nn.Conv2d(3, first, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(first, second, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(second, third, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.latent = nn.Linear(FEATURES, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, FEATURES),
            nn.ReLU(),
            nn.Unflatten(1, FEATURE_SHAPE),
            nn.ConvTranspose2d(third, second, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(second, first, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(first, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.latent(self.encoder(images))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(images))


class VariationalAutoencoder(DenoisingAutoencoder):
    """Usa un latente gaussiano y su media para reconstrucción determinista."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__(latent_dim)
        self.log_variance = nn.Linear(FEATURES, latent_dim)

    def posterior(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(images)
        return self.latent(features), self.log_variance(features).clamp(-12, 12)

    def forward_with_posterior(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_variance = self.posterior(images)
        latent = mean
        if self.training:
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        return self.decoder(latent), mean, log_variance

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_with_posterior(images)[0]


AUTOENCODERS = {"dae": DenoisingAutoencoder, "vae": VariationalAutoencoder}


def per_image_metrics(reconstructed: torch.Tensor, clean: torch.Tensor) -> dict[str, torch.Tensor]:
    """MSE y PSNR por parche NCHW. PSNR se limita a 120 dB si MSE ≤ 1e-12."""
    mse = (reconstructed - clean).square().mean(dim=(1, 2, 3))
    return {"mse": mse, "psnr": -10 * mse.clamp_min(PSNR_MSE_FLOOR).log10()}


def _to_tensor(image: Image.Image) -> torch.Tensor:
    pixels = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)


def tensor_to_image(image: torch.Tensor) -> Image.Image:
    pixels = image.detach().cpu().permute(1, 2, 0).clamp(0, 1)
    return Image.fromarray((pixels * 255).round().to(torch.uint8).numpy())


class UD8Service:
    """Contrato del orquestador. Recibe modelos ya cargados en modo evaluación."""

    nombre = "ud8_latent_vae"

    def __init__(
        self,
        dae: DenoisingAutoencoder | None = None,
        vae: VariationalAutoencoder | None = None,
        latent_path: Path | None = None,
    ) -> None:
        if (dae is None) != (vae is None):
            raise ValueError("El servicio requiere ambos autoencoders para inferencia.")
        self.models = {} if dae is None or vae is None else {"dae": dae.eval(), "vae": vae.eval()}
        self.modo = "real" if self.models else "stub"
        self.latent_path = latent_path

    def corromper(
        self, image: Image.Image, nivel_ruido: float = 0.10, nivel_nubes: float = 0.30, seed: int = SEED
    ) -> Image.Image:
        clean = _to_tensor(image.convert("RGB"))
        return tensor_to_image(corrupt_images(clean, nivel_ruido, nivel_nubes, seed)[0])

    @torch.inference_mode()
    def reconstruir(
        self, image: Image.Image, nivel_ruido: float = 0.10, nivel_nubes: float = 0.30, seed: int = SEED
    ) -> dict:
        clean_image = image.convert("RGB")
        if self.models:
            clean_image = clean_image.resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)
        clean = _to_tensor(clean_image)
        noisy = corrupt_images(clean, nivel_ruido, nivel_nubes, seed)
        images = {"ruidosa": tensor_to_image(noisy[0])}
        predictions = {"ruidosa": noisy}
        if self.models:
            for name, model in self.models.items():
                device = next(model.parameters()).device
                predictions[name] = model(noisy.to(device)).cpu()
                images[name] = tensor_to_image(predictions[name][0])
        else:
            # El tablero conserva su demostración hasta que el orquestador inyecte los modelos.
            for name, radius in (("dae", 0.8), ("vae", 1.6)):
                images[name] = images["ruidosa"].filter(ImageFilter.GaussianBlur(radius))
                predictions[name] = _to_tensor(images[name])
        metrics = {
            name: {key: value.item() for key, value in per_image_metrics(result, clean).items()}
            for name, result in predictions.items()
        }
        return {"limpia": clean_image, **images, "metricas": metrics}

    def espacio_latente(self) -> dict | None:
        if self.latent_path is None or not self.latent_path.is_file():
            return None
        return json.loads(self.latent_path.read_text(encoding="utf-8"))

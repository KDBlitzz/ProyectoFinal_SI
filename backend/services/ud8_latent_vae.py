"""UD8 - Corrupcion, DAE, VAE y espacio latente. STUB; la Parte 3 lo reemplaza.

La Parte 3 entrega la funcion de corrupcion real (ruido gaussiano + nubes sinteticas con
semilla); aqui hay una version minima para que el tablero funcione. PSNR y MSE son
reales y se pueden conservar.

Contrato:
    UD8Service().modo
    UD8Service().corromper(image, nivel_ruido, nivel_nubes, seed) -> PIL.Image
    UD8Service().reconstruir(image, nivel_ruido, nivel_nubes, seed) ->
        {"limpia", "ruidosa", "dae", "vae": PIL.Image,
         "metricas": {"ruidosa"|"dae"|"vae": {"psnr": float, "mse": float}}}
    UD8Service().espacio_latente() -> {"x": [...], "y": [...], "clase": [...]} | None  (t-SNE 2D)
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from backend.config import SEED


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, max_value: float = 1.0) -> float:
    error = mse(a, b)
    return float("inf") if error == 0 else float(10 * np.log10(max_value**2 / error))


def _to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def _to_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8))


class UD8Service:
    nombre = "ud8_latent_vae"

    def __init__(self) -> None:
        self.modo = "stub"

    def corromper(
        self, image: Image.Image, nivel_ruido: float = 0.1, nivel_nubes: float = 0.3, seed: int = SEED
    ) -> Image.Image:
        rng = np.random.default_rng(seed)
        clean = _to_array(image)
        height, width = clean.shape[:2]
        noisy = clean + rng.normal(0.0, nivel_ruido, clean.shape)
        cloud = Image.fromarray((rng.random((8, 8)) * 255).astype(np.uint8)).resize(
            (width, height), Image.Resampling.BICUBIC
        )
        mask = np.asarray(cloud, dtype=np.float32)[..., None] / 255.0
        mask = np.clip((mask - (1 - nivel_nubes)) / max(nivel_nubes, 1e-6), 0, 1) * nivel_nubes
        return _to_image(noisy * (1 - mask) + mask)

    def reconstruir(
        self, image: Image.Image, nivel_ruido: float = 0.1, nivel_nubes: float = 0.3, seed: int = SEED
    ) -> dict:
        clean_img = image.convert("RGB")
        noisy_img = self.corromper(clean_img, nivel_ruido, nivel_nubes, seed)
        dae_img = noisy_img.filter(ImageFilter.GaussianBlur(0.8))
        vae_img = noisy_img.filter(ImageFilter.GaussianBlur(1.6))
        clean = _to_array(clean_img)
        metricas = {
            nombre: {"psnr": psnr(clean, _to_array(img)), "mse": mse(clean, _to_array(img))}
            for nombre, img in (("ruidosa", noisy_img), ("dae", dae_img), ("vae", vae_img))
        }
        return {"limpia": clean_img, "ruidosa": noisy_img, "dae": dae_img, "vae": vae_img, "metricas": metricas}

    def espacio_latente(self) -> dict | None:
        return None

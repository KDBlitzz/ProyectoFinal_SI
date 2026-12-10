"""UD6 - CNN residual desde cero + Grad-CAM. STUB de la Parte 5; la Parte 1 lo reemplaza.

Contrato (no cambiar las firmas ni las llaves):
    UD6Service().modo                    -> "stub" | "real"
    UD6Service().predict(image)          -> {"clase", "confianza", "probabilidades": {clase: p}}
    UD6Service().gradcam(image)          -> np.ndarray (H, W) float en [0, 1]
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from backend.config import CLASS_NAMES
from backend.services._stub_utils import fake_probabilities, image_seed


class UD6Service:
    nombre = "ud6_cnn"
    modelo = "CNN residual (stub)"

    def __init__(self) -> None:
        self.modo = "stub"

    def predict(self, image: Image.Image) -> dict:
        probs = fake_probabilities(image, CLASS_NAMES, salt=6)
        clase = max(probs, key=probs.get)
        return {"clase": clase, "confianza": probs[clase], "probabilidades": probs}

    def gradcam(self, image: Image.Image) -> np.ndarray:
        rng = np.random.default_rng(image_seed(image))
        height, width = image.size[1], image.size[0]
        yy, xx = np.mgrid[0:height, 0:width]
        cy, cx = rng.uniform(0.3, 0.7) * height, rng.uniform(0.3, 0.7) * width
        sigma = 0.25 * min(height, width)
        heat = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)))
        return (heat / heat.max()).astype(np.float32)

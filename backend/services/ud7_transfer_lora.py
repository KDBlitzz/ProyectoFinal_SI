"""UD7 - Full Fine-Tuning y LoRA sobre DINOv2 ViT-S/14. STUB; la Parte 2 lo reemplaza.

Contrato:
    UD7Service().modo                    -> "stub" | "real"
    UD7Service().mejor_modelo            -> "full_ft" | "lora" (el que mejor F1 da en validacion)
    UD7Service().predict(image, modelo)  -> igual que UD6; modelo en {"mejor", "full_ft", "lora"}
"""

from __future__ import annotations

from PIL import Image

from backend.config import CLASS_NAMES
from backend.services._stub_utils import fake_probabilities


class UD7Service:
    nombre = "ud7_transfer_lora"
    modelos = ("full_ft", "lora")

    def __init__(self) -> None:
        self.modo = "stub"
        self.mejor_modelo = "lora"

    def predict(self, image: Image.Image, modelo: str = "mejor") -> dict:
        if modelo == "mejor":
            modelo = self.mejor_modelo
        if modelo not in self.modelos:
            raise ValueError(f"modelo debe ser 'mejor' o uno de {self.modelos}")
        probs = fake_probabilities(image, CLASS_NAMES, salt=7 + self.modelos.index(modelo))
        clase = max(probs, key=probs.get)
        return {
            "modelo": modelo,
            "clase": clase,
            "confianza": probs[clase],
            "probabilidades": probs,
        }

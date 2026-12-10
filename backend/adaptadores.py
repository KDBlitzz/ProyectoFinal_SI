"""Adaptadores del orquestador (Parte 5) hacia los servicios reales de las otras partes.

* UD7: Brandon expone funciones (``run_ud7_transfer``); el orquestador espera un objeto con
  ``predict(image, modelo)``, ``mejor_modelo`` y ``modo``. ``UD7Adapter`` hace de puente sin
  tocar su archivo.
* UD8: ``cargar_ud8`` carga los checkpoints de Flores (DAE y VAE) y los inyecta en
  ``UD8Service`` para que salga en modo real.

Si faltan los checkpoints, ambos caen a modo ``stub`` (cifras de demostracion marcadas); si
un checkpoint existe pero esta danado, el error se propaga en vez de esconderse.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import CLASS_NAMES, EXPERIMENTS_ROOT, MODELS_ROOT
from backend.services._stub_utils import fake_probabilities

SELECCION_UD7 = "ud7_seleccion.json"  # lo escribe el notebook de Brandon en models/


class UD7Adapter:
    """Presenta run_ud7_transfer(...) con el contrato UD7Service que usa el orquestador."""

    nombre = "ud7_transfer_lora"
    modelos = ("full_ft", "lora")

    def __init__(self, raiz_modelos: Path | str | None = None) -> None:
        self._raiz = Path(raiz_modelos) if raiz_modelos is not None else MODELS_ROOT
        try:  # timm/torch pesados: si no estan, el servicio queda en stub en vez de romper el tablero
            from backend.services import ud7_transfer_lora as modulo
        except ImportError:
            modulo = None
        self._modulo = modulo
        self.disponibles = (
            [m for m in self.modelos if modulo.ruta_checkpoint(m == "lora", raiz=self._raiz).is_file()]
            if modulo is not None
            else []
        )
        self.modo = "real" if self.disponibles else "stub"
        self.mejor_modelo = self._elegir_mejor()

    def _elegir_mejor(self) -> str:
        seleccion = self._raiz / SELECCION_UD7
        if seleccion.is_file():
            elegido = json.loads(seleccion.read_text(encoding="utf-8")).get("mejor_modelo")
            if elegido in self.modelos and (self.modo == "stub" or elegido in self.disponibles):
                return elegido
        return self.disponibles[0] if self.disponibles else "lora"

    def predict(self, image: Image.Image, modelo: str = "mejor") -> dict:
        if modelo == "mejor":
            modelo = self.mejor_modelo
        if modelo not in self.modelos:
            raise ValueError(f"modelo debe ser 'mejor' o uno de {self.modelos}")

        if self.modo == "stub":
            probs = fake_probabilities(image, CLASS_NAMES, salt=7 + self.modelos.index(modelo))
            clase = max(probs, key=probs.get)
            return {"modelo": modelo, "clase": clase, "confianza": probs[clase], "probabilidades": probs}

        if modelo not in self.disponibles:
            raise FileNotFoundError(f"Falta el checkpoint de UD7 para '{modelo}' en {self._raiz}.")
        import torch

        pixeles = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixeles).permute(2, 0, 1)
        dto = self._modulo.run_ud7_transfer(tensor, use_lora=modelo == "lora", raiz_modelos=self._raiz)
        if dto["estado"] != "OK":
            raise RuntimeError(f"UD7 no pudo predecir: {dto['estado']} {dto.get('detalle', '')}")
        return {
            "modelo": modelo,
            "clase": dto["clase_pred"],
            "confianza": dto["prob"],
            "probabilidades": dto["probabilidades"],
        }


def cargar_ud8():
    """UD8Service con el DAE y el VAE de Flores cargados (modo real) o en stub si faltan."""
    import torch

    from backend.services.ud8_latent_vae import AUTOENCODERS, UD8Service

    modelos = {}
    for nombre, clase_modelo in AUTOENCODERS.items():
        pesos = MODELS_ROOT / f"ud8_{nombre}.pt"
        metadatos = pesos.with_suffix(".json")
        if not (pesos.is_file() and metadatos.is_file()):
            return UD8Service()
        arquitectura = json.loads(metadatos.read_text(encoding="utf-8"))
        modelo = clase_modelo(latent_dim=arquitectura["latent_dim"])
        modelo.load_state_dict(torch.load(pesos, map_location="cpu", weights_only=True))
        modelos[nombre] = modelo
    return UD8Service(**modelos, latent_path=EXPERIMENTS_ROOT / "ud8_latent_vae.json")

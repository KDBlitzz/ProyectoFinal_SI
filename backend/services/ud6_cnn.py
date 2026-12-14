"""Servicio UD6 (Capa 2): CNN residual entrenada desde cero + Grad-CAM.

Responsable: Diego Lara (Parte 1).

La red parte de MiniResNetClassifier, el proyecto integrador del notebook de clase
"Guia_Interactiva_RNAP_UD6_CNN" (Día 5, Ing. Kevin Fúnez): una convolución inicial,
un bloque residual (dos convoluciones 3x3 más la conexión de atajo) y un clasificador.
Aquí ese bloque se repite en cuatro etapas, cada convolución lleva BatchNorm y el
Flatten de 8 192 entradas se cambia por un promedio global, porque los parches entran
a 128 x 128 y no a 32 x 32.

Grad-CAM no se vio en clase. Se implementa con hooks, igual que los forward hooks que
se usaron en UD7 (Día 1) para ver los mapas de activación de ResNet-18.

Contrato con el orquestador (no cambiar las firmas ni las llaves):
    UD6Service().modo            -> "stub" | "real"
    UD6Service().predict(image)  -> {"clase", "confianza", "probabilidades": {clase: p}}
    UD6Service().gradcam(image)  -> np.ndarray (H, W) float en [0, 1]

Este módulo no importa nada de interfaz gráfica.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from backend.config import CLASS_NAMES, IMG_SIZE_CNN, MODELS_ROOT, NUM_CLASSES
from backend.services._stub_utils import fake_probabilities, image_seed

NOMBRE_MODELO = "ud6_cnn"
ANCHOS = (32, 64, 128, 256)  # canales de salida de cada etapa
DROPOUT_P = 0.2


# ---------------------------------------------------------------------------
# Arquitectura
# ---------------------------------------------------------------------------
class BloqueResidual(nn.Module):
    """Dos convoluciones 3x3 con BatchNorm y una conexión de atajo (skip connection).

    Si el bloque cambia el número de canales o reduce el tamaño (stride 2), la identidad
    ya no tiene la misma forma que la salida; en ese caso el atajo usa una convolución
    1x1 para igualarla antes de sumar.
    """

    def __init__(self, canales_in: int, canales_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(canales_in, canales_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(canales_out)
        self.conv2 = nn.Conv2d(canales_out, canales_out, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(canales_out)
        self.relu = nn.ReLU()
        if stride != 1 or canales_in != canales_out:
            self.atajo = nn.Sequential(
                nn.Conv2d(canales_in, canales_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(canales_out),
            )
        else:
            self.atajo = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identidad = self.atajo(x)  # la derivación rápida
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identidad  # suma de la identidad (skip connection)
        return self.relu(out)


class CNNResidual(nn.Module):
    """CNN residual ligera para parches EuroSAT de 128 x 128.

    Tamaño de los mapas: 128 -> 64 (tallo) -> 64 -> 32 -> 16 -> 16 (etapas).
    La última etapa conserva los 16 x 16 para que el mapa de Grad-CAM tenga detalle.
    """

    def __init__(
        self,
        num_clases: int = NUM_CLASSES,
        anchos: tuple[int, ...] = ANCHOS,
        dropout_p: float = DROPOUT_P,
    ) -> None:
        super().__init__()
        if len(anchos) != 4:
            raise ValueError("anchos debe tener cuatro valores, uno por etapa.")
        a1, a2, a3, a4 = anchos
        # 1. Tallo: de 3 canales RGB a a1 canales, bajando de 128 a 64
        self.tallo = nn.Sequential(
            nn.Conv2d(3, a1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(a1),
            nn.ReLU(),
        )
        # 2. Cuatro etapas residuales
        self.etapas = nn.Sequential(
            BloqueResidual(a1, a1, stride=1),  # 64 x 64
            BloqueResidual(a1, a2, stride=2),  # 32 x 32
            BloqueResidual(a2, a3, stride=2),  # 16 x 16
            BloqueResidual(a3, a4, stride=1),  # 16 x 16
        )
        # 3. Clasificador: promedio global, dropout y capa lineal
        self.promedio = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_p)
        self.fc_salida = nn.Linear(a4, num_clases)

    def extraer(self, x: torch.Tensor) -> torch.Tensor:
        """Mapas de activación de la última etapa: (N, a4, 16, 16) con entrada de 128."""
        return self.etapas(self.tallo(x))

    def clasificar(self, mapas: torch.Tensor) -> torch.Tensor:
        vector = self.promedio(mapas).flatten(1)
        return self.fc_salida(self.dropout(vector))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.clasificar(self.extraer(x))


def construir_cnn(
    num_clases: int = NUM_CLASSES, anchos: tuple[int, ...] = ANCHOS, dropout_p: float = DROPOUT_P
) -> CNNResidual:
    return CNNResidual(num_clases=num_clases, anchos=tuple(anchos), dropout_p=dropout_p)


def contar_parametros(modelo: nn.Module) -> dict[str, float]:
    totales = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return {
        "parametros_totales": totales,
        "parametros_entrenables": entrenables,
        "pct_entrenables": round(100 * entrenables / totales, 4),
    }


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def calcular_gradcam(modelo: CNNResidual, x: torch.Tensor, clase: int | None = None) -> tuple[np.ndarray, int]:
    """Mapa Grad-CAM de UNA imagen ya normalizada, de forma (1, 3, H, W).

    Pasos:
      1. Un forward hook guarda los mapas de activación A de la última etapa.
      2. Un backward hook guarda el gradiente del puntaje de la clase respecto a A.
      3. El peso de cada canal es el promedio espacial de su gradiente.
      4. El mapa es ReLU(suma de peso_k * A_k), llevado al tamaño de la imagen y a [0, 1].

    Devuelve (mapa (H, W) en [0, 1], índice de la clase explicada). Si no se indica la
    clase, explica la que predice el modelo.
    """
    if x.dim() != 4 or x.shape[0] != 1:
        raise ValueError("Grad-CAM espera una sola imagen con forma (1, 3, H, W).")
    guardado: dict[str, torch.Tensor] = {}
    capa = modelo.etapas[-1]
    gancho_ida = capa.register_forward_hook(lambda _m, _e, salida: guardado.__setitem__("mapas", salida))
    gancho_vuelta = capa.register_full_backward_hook(
        lambda _m, _ge, grad_salida: guardado.__setitem__("gradientes", grad_salida[0])
    )
    estaba_entrenando = modelo.training
    modelo.eval()
    try:
        with torch.enable_grad():
            logits = modelo(x)
            indice = int(logits.argmax(dim=1)) if clase is None else int(clase)
            modelo.zero_grad(set_to_none=True)
            logits[0, indice].backward()
    finally:
        gancho_ida.remove()
        gancho_vuelta.remove()
        modelo.train(estaba_entrenando)

    mapas = guardado["mapas"].detach()  # (1, C, h, w)
    gradientes = guardado["gradientes"].detach()  # (1, C, h, w)
    pesos = gradientes.mean(dim=(2, 3), keepdim=True)  # importancia de cada canal
    cam = F.relu((pesos * mapas).sum(dim=1, keepdim=True))  # (1, 1, h, w)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    maximo = cam.max()
    if maximo > 0:
        cam = cam / maximo
    return cam.cpu().numpy().astype(np.float32), indice


# ---------------------------------------------------------------------------
# Checkpoint y preprocesamiento
# ---------------------------------------------------------------------------
def ruta_checkpoint(raiz: Path | str | None = None) -> Path:
    raiz = MODELS_ROOT if raiz is None else Path(raiz)
    return raiz / f"{NOMBRE_MODELO}.pt"


def guardar_modelo(modelo: CNNResidual, metadatos: dict, raiz: Path | str | None = None) -> Path:
    """Guarda los pesos (.pt) y un .json con lo necesario para reconstruir la red."""
    ruta = ruta_checkpoint(raiz)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in modelo.state_dict().items()}, ruta)
    ruta.with_suffix(".json").write_text(json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def cargar_modelo(raiz: Path | str | None = None) -> tuple[CNNResidual, dict]:
    ruta = ruta_checkpoint(raiz)
    metadatos = json.loads(ruta.with_suffix(".json").read_text(encoding="utf-8"))
    modelo = construir_cnn(
        num_clases=len(metadatos["clases"]),
        anchos=tuple(metadatos["anchos"]),
        dropout_p=metadatos["dropout_p"],
    )
    modelo.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    return modelo.eval(), metadatos


def preparar_imagen(image: Image.Image, metadatos: dict) -> torch.Tensor:
    """PIL RGB -> tensor (1, 3, L, L) con el mismo reescalado y normalización del entrenamiento."""
    lado = int(metadatos["tamano_entrada"])
    rgb = image.convert("RGB").resize((lado, lado), Image.Resampling.BILINEAR)
    pixeles = torch.from_numpy(np.array(rgb, dtype=np.float32, copy=True) / 255.0).permute(2, 0, 1)
    media = torch.tensor(metadatos["media"], dtype=torch.float32).view(3, 1, 1)
    desv = torch.tensor(metadatos["desv"], dtype=torch.float32).view(3, 1, 1)
    return ((pixeles - media) / desv).unsqueeze(0)


# ---------------------------------------------------------------------------
# Servicio para el orquestador (Capa 2 -> DTO)
# ---------------------------------------------------------------------------
class UD6Service:
    nombre = "ud6_cnn"

    def __init__(self, raiz_modelos: Path | str | None = None) -> None:
        ruta = ruta_checkpoint(raiz_modelos)
        if ruta.is_file() and ruta.with_suffix(".json").is_file():
            # Si el checkpoint existe pero está dañado, el error se propaga: no se esconde.
            self._modelo, self._metadatos = cargar_modelo(raiz_modelos)
            self.clases = tuple(self._metadatos["clases"])
            self.modo = "real"
            self.modelo = "CNN residual desde cero"
        else:
            self._modelo, self._metadatos = None, None
            self.clases = tuple(CLASS_NAMES)
            self.modo = "stub"
            self.modelo = "CNN residual (stub)"

    def predict(self, image: Image.Image) -> dict:
        if self.modo == "stub":  # cifras de demostración, marcadas por self.modo
            probs = fake_probabilities(image, CLASS_NAMES, salt=6)
            clase = max(probs, key=probs.get)
            return {"clase": clase, "confianza": probs[clase], "probabilidades": probs}
        x = preparar_imagen(image, self._metadatos)
        with torch.no_grad():
            probabilidades = torch.softmax(self._modelo(x), dim=1)[0]
        indice = int(probabilidades.argmax())
        return {
            "clase": self.clases[indice],
            "confianza": float(probabilidades[indice]),
            "probabilidades": {c: float(p) for c, p in zip(self.clases, probabilidades)},
        }

    def gradcam(self, image: Image.Image) -> np.ndarray:
        """Mapa de calor del tamaño de la imagen recibida, con valores en [0, 1]."""
        ancho, alto = image.size
        if self.modo == "stub":
            rng = np.random.default_rng(image_seed(image))
            yy, xx = np.mgrid[0:alto, 0:ancho]
            cy, cx = rng.uniform(0.3, 0.7) * alto, rng.uniform(0.3, 0.7) * ancho
            sigma = 0.25 * min(alto, ancho)
            calor = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)))
            return (calor / calor.max()).astype(np.float32)
        x = preparar_imagen(image, self._metadatos)
        mapa, _ = calcular_gradcam(self._modelo, x)
        if mapa.shape != (alto, ancho):
            tensor = torch.from_numpy(mapa)[None, None]
            mapa = F.interpolate(tensor, size=(alto, ancho), mode="bilinear", align_corners=False)[0, 0].numpy()
        return np.clip(mapa, 0.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    red = construir_cnn()
    print(red)
    print(contar_parametros(red))
    print("Salida con un lote de prueba:", tuple(red(torch.zeros(2, 3, IMG_SIZE_CNN, IMG_SIZE_CNN)).shape))

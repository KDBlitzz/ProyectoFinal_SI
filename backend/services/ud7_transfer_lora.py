"""Servicio UD7 (Capa 2): ViT-B/16 de timm con Full Fine-Tuning o con LoRA.

Responsable: Brandon Hernández (Parte 2).

La capa LoRALinear y la inyección en las proyecciones MLP de cada bloque están
adaptadas del notebook de clase "Guia_Interactiva_RNAP_UD7_Transfer_Learning"
(Día 4, Ing. Kevin Fúnez). En clase se usó el vit_b_16 de torchvision; aquí el
mismo ViT-B/16 se carga desde timm, como pide la ficha del Equipo 2, y las capas
MLP se llaman blocks[i].mlp.fc1 y blocks[i].mlp.fc2.

El protocolo de Full Fine-Tuning sigue el Día 3 de clase (fase 1: solo cabeza;
fase 2: descongelar con tasas de aprendizaje discriminativas). En clase se hizo
sobre ResNet-18; aquí la fase 2 descongela todo el ViT por grupos de bloques.

Este módulo no importa nada de interfaz: devuelve diccionarios (DTO) que el
orquestador de backend/pipeline.py convierte en JSON.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.config import CLASS_NAMES, MODELS_ROOT, NUM_CLASSES

NOMBRE_BACKBONE = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
RANGOS_LORA = (4, 8, 16)
RANGO_H2 = 8

# Multiplicadores de la fase 2 del Full Fine-Tuning, por grupo de capas.
# Adaptación del patrón ×0.05 / ×0.20 / ×1.0 del Día 3 (ResNet-18) a los 12 bloques del ViT.
MULTIPLICADORES_FASE2 = {
    "embeddings_y_bloques_0_3": 0.05,
    "bloques_4_7": 0.20,
    "bloques_8_11_y_norm_final": 0.50,
    "cabeza": 1.00,
}


# ---------------------------------------------------------------------------
# LoRA (adaptado de clase, UD7 Día 4)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Envoltorio LoRA (Hu et al., 2022) sobre una nn.Linear preentrenada.

    Congela W_0 y b_0 y agrega A (r × in) y B (out × r). A se inicializa con
    Kaiming uniforme y B con ceros, así que en t = 0 la salida es idéntica a la
    de la capa original: ΔW = (alpha / r) · B @ A = 0.
    """

    def __init__(self, capa_base: nn.Linear, r: int = 4, alpha: float = 8.0, dropout_p: float = 0.05):
        super().__init__()
        if r <= 0:
            raise ValueError("El rango r debe ser positivo.")
        self.base = capa_base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(r, capa_base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(capa_base.out_features, r))
        self.lora_drop = nn.Dropout(p=dropout_p)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        salida_base = self.base(x)
        salida_lora = F.linear(F.linear(self.lora_drop(x), self.lora_A), self.lora_B) * self.scaling
        return salida_base + salida_lora

    @torch.no_grad()
    def fusionar_a_linear(self) -> nn.Linear:
        """Weight merging: W = W_0 + (alpha / r) · B @ A en una nn.Linear normal."""
        fusionada = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        fusionada.weight.copy_(self.base.weight + (self.lora_B @ self.lora_A) * self.scaling)
        if self.base.bias is not None:
            fusionada.bias.copy_(self.base.bias)
        return fusionada


# ---------------------------------------------------------------------------
# Construcción del backbone
# ---------------------------------------------------------------------------
def construir_vit(preentrenado: bool = True, num_classes: int = NUM_CLASSES) -> nn.Module:
    """ViT-B/16 de timm con una cabeza nueva de num_classes salidas."""
    return timm.create_model(NOMBRE_BACKBONE, pretrained=preentrenado, num_classes=num_classes)


def normalizacion_backbone(modelo: nn.Module) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Media y desviación que espera el backbone (los ViT AugReg de timm usan 0.5, no las de ImageNet).

    Se le pasa a build_eurosat_dataloaders(normalization=...).
    """
    config = timm.data.resolve_model_data_config(modelo)
    return tuple(config["mean"]), tuple(config["std"])


def tamano_entrada(modelo: nn.Module) -> int:
    """Lado de la imagen que espera el backbone (224)."""
    return int(timm.data.resolve_model_data_config(modelo)["input_size"][-1])


def _proyecciones_mlp(modelo: nn.Module) -> list[tuple[nn.Module, str]]:
    """Las 24 proyecciones lineales MLP (fc1 y fc2 de cada uno de los 12 bloques)."""
    proyecciones = []
    for bloque in modelo.blocks:
        for nombre in ("fc1", "fc2"):
            capa = getattr(bloque.mlp, nombre)
            if not isinstance(capa, (nn.Linear, LoRALinear)):
                raise TypeError(f"Se esperaba una capa lineal en mlp.{nombre}, se encontró {type(capa).__name__}.")
            proyecciones.append((bloque.mlp, nombre))
    return proyecciones


# ---------------------------------------------------------------------------
# Variante LoRA
# ---------------------------------------------------------------------------
def inyectar_lora(modelo: nn.Module, r: int = RANGO_H2, alpha: float | None = None, dropout_p: float = 0.05) -> nn.Module:
    """Congela todo el ViT e inyecta LoRALinear en fc1 y fc2 de los 12 bloques.

    alpha por defecto es 2·r, la misma razón que en clase (r = 4, alpha = 8).
    La cabeza nueva queda entrenable.
    """
    alpha = 2.0 * r if alpha is None else alpha
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    for mlp, nombre in _proyecciones_mlp(modelo):
        setattr(mlp, nombre, LoRALinear(getattr(mlp, nombre), r=r, alpha=alpha, dropout_p=dropout_p))
    for parametro in modelo.head.parameters():
        parametro.requires_grad = True
    return modelo


def fusionar_lora(modelo: nn.Module) -> nn.Module:
    """Copia del modelo con cada LoRALinear colapsada en una nn.Linear (inferencia sin costo extra)."""
    fusionado = copy.deepcopy(modelo)
    for mlp, nombre in _proyecciones_mlp(fusionado):
        capa = getattr(mlp, nombre)
        if isinstance(capa, LoRALinear):
            setattr(mlp, nombre, capa.fusionar_a_linear())
    return fusionado


def estado_lora(modelo: nn.Module) -> dict[str, torch.Tensor]:
    """Solo los tensores LoRA y la cabeza: lo que se guarda como checkpoint del adaptador."""
    return {k: v.detach().cpu() for k, v in modelo.state_dict().items() if "lora_" in k or k.startswith("head.")}


# ---------------------------------------------------------------------------
# Variante Full Fine-Tuning (protocolo de 2 fases)
# ---------------------------------------------------------------------------
def preparar_fase1(modelo: nn.Module) -> nn.Module:
    """Fase 1: backbone congelado, solo la cabeza entrena."""
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    for parametro in modelo.head.parameters():
        parametro.requires_grad = True
    return modelo


def preparar_fase2(modelo: nn.Module) -> nn.Module:
    """Fase 2: todo el ViT entrena (Full Fine-Tuning)."""
    for parametro in modelo.parameters():
        parametro.requires_grad = True
    return modelo


def _grupo_de(nombre_parametro: str, n_bloques: int) -> str:
    if nombre_parametro.startswith("head."):
        return "cabeza"
    if nombre_parametro.startswith("blocks."):
        indice = int(nombre_parametro.split(".")[1])
        tercio = n_bloques // 3
        if indice < tercio:
            return "embeddings_y_bloques_0_3"
        if indice < 2 * tercio:
            return "bloques_4_7"
        return "bloques_8_11_y_norm_final"
    if nombre_parametro.startswith(("norm.", "fc_norm.")):
        return "bloques_8_11_y_norm_final"
    # patch_embed, cls_token y pos_embed: lo más cercano a la entrada
    return "embeddings_y_bloques_0_3"


def grupos_discriminativos(modelo: nn.Module, lr_base: float) -> list[dict]:
    """Grupos de parámetros para AdamW con una tasa distinta por profundidad (fase 2).

    Solo incluye parámetros entrenables; cada uno queda en exactamente un grupo.
    """
    n_bloques = len(modelo.blocks)
    grupos: dict[str, list[nn.Parameter]] = {nombre: [] for nombre in MULTIPLICADORES_FASE2}
    for nombre, parametro in modelo.named_parameters():
        if parametro.requires_grad:
            grupos[_grupo_de(nombre, n_bloques)].append(parametro)
    return [
        {"params": parametros, "lr": lr_base * MULTIPLICADORES_FASE2[nombre], "name": nombre}
        for nombre, parametros in grupos.items()
        if parametros
    ]


# ---------------------------------------------------------------------------
# Auditoría de parámetros
# ---------------------------------------------------------------------------
def contar_parametros(modelo: nn.Module) -> dict[str, float]:
    totales = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return {
        "parametros_totales": totales,
        "parametros_entrenables": entrenables,
        "pct_entrenables": round(100.0 * entrenables / totales, 4),
    }


# ---------------------------------------------------------------------------
# Servicio para el orquestador (Capa 2 -> DTO)
# ---------------------------------------------------------------------------
def ruta_checkpoint(use_lora: bool, r: int = RANGO_H2, raiz: Path | None = None) -> Path:
    raiz = MODELS_ROOT if raiz is None else Path(raiz)
    return raiz / (f"ud7_vit_lora_r{r}.pt" if use_lora else "ud7_vit_full_ft.pt")


_CACHE_MODELOS: dict[str, nn.Module] = {}


def _cargar_modelo(use_lora: bool, r: int, ruta: Path) -> nn.Module:
    clave = str(ruta)
    if clave not in _CACHE_MODELOS:
        if use_lora:
            # El checkpoint LoRA guarda solo adaptadores y cabeza: el backbone sale de los pesos de timm.
            modelo = inyectar_lora(construir_vit(preentrenado=True), r=r)
            modelo.load_state_dict(torch.load(ruta, map_location="cpu"), strict=False)
            modelo = fusionar_lora(modelo)
        else:
            modelo = construir_vit(preentrenado=False)
            modelo.load_state_dict(torch.load(ruta, map_location="cpu"))
        _CACHE_MODELOS[clave] = modelo.eval()
    return _CACHE_MODELOS[clave]


def _preparar_imagen(image_tensor: torch.Tensor, modelo: nn.Module) -> torch.Tensor:
    """Recibe RGB float en [0, 1], (3, H, W) o (N, 3, H, W); devuelve el lote listo para el ViT."""
    x = image_tensor.float()
    if x.dim() == 3:
        x = x.unsqueeze(0)
    lado = tamano_entrada(modelo)
    if x.shape[-1] != lado or x.shape[-2] != lado:
        # Bilineal, igual que el cargador compartido con el que se entrenó (data/datasets.py).
        x = F.interpolate(x, size=(lado, lado), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    media, desv = normalizacion_backbone(modelo)
    media_t = torch.tensor(media, dtype=x.dtype).view(1, 3, 1, 1)
    desv_t = torch.tensor(desv, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - media_t) / desv_t


def run_ud7_transfer(
    image_tensor: torch.Tensor | None = None,
    use_lora: bool = True,
    r: int = RANGO_H2,
    raiz_modelos: Path | None = None,
) -> dict:
    """Clasifica una imagen EuroSAT con el ViT-B/16 (LoRA o Full FT) y devuelve un DTO.

    Si todavía no existe el checkpoint entrenado, lo dice en "estado" en vez de
    inventar una predicción.
    """
    modelo_nombre = f"ViT-B/16 + LoRA (r={r})" if use_lora else "ViT-B/16 Full Fine-Tuning"
    dto = {
        "unidad": "UD7",
        "modelo": modelo_nombre,
        "backbone": NOMBRE_BACKBONE,
        "estado": None,
        "clase_pred": None,
        "prob": None,
        "probabilidades": None,
    }

    ruta = ruta_checkpoint(use_lora, r, raiz_modelos)
    if not ruta.is_file():
        dto["estado"] = "sin_checkpoint"
        dto["detalle"] = f"Falta el modelo entrenado: {ruta.name}"
        return dto
    if image_tensor is None:
        dto["estado"] = "sin_imagen"
        return dto

    modelo = _cargar_modelo(use_lora, r, ruta)
    with torch.no_grad():
        probabilidades = torch.softmax(modelo(_preparar_imagen(image_tensor, modelo)), dim=1)[0]
    indice = int(probabilidades.argmax())
    dto.update(
        estado="OK",
        clase_pred=CLASS_NAMES[indice],
        prob=round(float(probabilidades[indice]), 4),
        probabilidades={c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probabilidades)},
    )
    return dto

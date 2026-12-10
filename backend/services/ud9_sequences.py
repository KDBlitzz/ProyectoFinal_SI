"""UD9 sequence-model service consumed by the application backend."""

from __future__ import annotations

import csv
from typing import Any

import numpy as np
import pandas as pd

from backend.config import DEVICE, EXPERIMENTS_ROOT, MODELS_ROOT, SEQUENCE_DATA_ROOT
from backend.services.secuencias import (
    ModeloSecuencial,
    cargar_modelo_secuencial,
    predecir_riesgo,
)
from data.datos_clima import FEATURES_CLIMA, VENTANA_DIAS


CARACTERISTICAS = ("temperatura", "humedad", "viento", "lluvia")
_REGION_DISPLAY = {"Sidi_Bel_Abbes": "Sidi Bel-Abbes"}
_COLUMNAS_VENTANA = tuple(
    f"{feature}_lag_{lag:02d}"
    for lag in range(VENTANA_DIAS, 0, -1)
    for feature in FEATURES_CLIMA
)


class UD9Service:
    """Expose real test windows and model predictions through the Parte 5 API."""

    nombre = "ud9_sequences"

    def __init__(self) -> None:
        self.modo = "stub"
        self.mejor_modelo = "gru"
        self._umbral = 0.5
        self._modelo: ModeloSecuencial | None = None
        self._metadata: dict[str, Any] | None = None
        self._ventanas: dict[str, Any] | None = None

        pesos = MODELS_ROOT / "mejor_secuencial.pt"
        metadata = MODELS_ROOT / "mejor_secuencial.json"
        if pesos.exists() or metadata.exists():
            self._modelo, self._metadata = cargar_modelo_secuencial()
            self.modo = "real"
            self.mejor_modelo = self._metadata["arquitectura"]["tipo"]
            self._umbral = float(self._metadata["umbral_optimo"])

    def ventanas_prueba(self) -> dict[str, Any]:
        if self._ventanas is not None:
            return self._ventanas

        archivos = sorted(SEQUENCE_DATA_ROOT.glob("clima_*_test.csv"))
        if not archivos:
            raise FileNotFoundError(
                f"No se encontraron ventanas de prueba en {SEQUENCE_DATA_ROOT}; "
                "ejecuta python -m data.datos_clima."
            )
        frames = [pd.read_csv(archivo) for archivo in archivos]
        prueba = pd.concat(frames, ignore_index=True)
        columnas_requeridas = {
            "fecha_objetivo",
            "region",
            "etiqueta",
            *_COLUMNAS_VENTANA,
        }
        faltantes = columnas_requeridas.difference(prueba.columns)
        if faltantes:
            raise ValueError(
                f"Los CSV de prueba no contienen las columnas UD9 requeridas: {sorted(faltantes)}"
            )
        prueba = prueba.sort_values(["fecha_objetivo", "region"]).reset_index(drop=True)
        X = prueba[list(_COLUMNAS_VENTANA)].to_numpy(dtype=np.float32).reshape(
            -1, VENTANA_DIAS, len(FEATURES_CLIMA)
        )
        self._ventanas = {
            "X": X,
            "y": prueba["etiqueta"].to_numpy(dtype=np.int64),
            "caracteristicas": list(CARACTERISTICAS),
            "region": [
                _REGION_DISPLAY.get(region, region) for region in prueba["region"]
            ],
            "fecha": prueba["fecha_objetivo"].astype(str).tolist(),
        }
        return self._ventanas

    def predict(self, ventana: np.ndarray) -> dict[str, Any]:
        ventana = np.asarray(ventana, dtype=np.float32)
        if ventana.shape != (VENTANA_DIAS, len(FEATURES_CLIMA)):
            raise ValueError(
                f"ventana debe tener forma ({VENTANA_DIAS}, {len(FEATURES_CLIMA)})."
            )
        if not np.isfinite(ventana).all():
            raise ValueError("ventana contiene valores no finitos.")

        if self._modelo is not None and self._metadata is not None:
            probabilidad = predecir_riesgo(
                self._modelo, ventana, self._metadata, device=DEVICE
            )
        else:
            calor = (ventana[:, 0].mean() - 20) / 15 - (
                ventana[:, 1].mean() - 30
            ) / 50
            probabilidad = float(1 / (1 + np.exp(-4 * (calor - 0.5))))

        return {
            "modelo": self.mejor_modelo,
            "probabilidad": probabilidad,
            "umbral": self._umbral,
            "alerta": probabilidad >= self._umbral,
        }

    def auditoria_regiones(self) -> list[dict[str, Any]] | None:
        ruta = EXPERIMENTS_ROOT / "sequences" / "auditoria_sesgo_geografico.csv"
        if not ruta.is_file():
            return None

        with ruta.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            columnas = {"entrenamiento", "prueba", "f1_test", "auc_test"}
            if reader.fieldnames is None or not columnas.issubset(reader.fieldnames):
                raise ValueError(f"El archivo de auditoría no tiene las columnas esperadas: {ruta}")
            return [
                {
                    "entrenado_en": _REGION_DISPLAY.get(row["entrenamiento"], row["entrenamiento"]),
                    "probado_en": _REGION_DISPLAY.get(row["prueba"], row["prueba"]),
                    "f1": float(row["f1_test"]),
                    "auc": (
                        float(row["auc_test"])
                        if row["auc_test"].strip().casefold() not in {"", "nan", "none"}
                        else None
                    ),
                }
                for row in reader
            ]

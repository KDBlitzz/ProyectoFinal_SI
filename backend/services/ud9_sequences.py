"""UD9 - RNN, Bi-LSTM y GRU sobre ventanas climaticas. STUB; la Parte 4 lo reemplaza.

Las ventanas de demostracion de este stub son sinteticas y solo sirven para desarrollar la
interfaz; el servicio real debe leer las ventanas de PRUEBA reales (particion cronologica).

Contrato:
    UD9Service().modo
    UD9Service().mejor_modelo                -> "rnn" | "bilstm" | "gru"
    UD9Service().ventanas_prueba()           -> {"X": np.ndarray (N, 30, F), "y": np.ndarray (N,),
                                                 "caracteristicas": [str], "region": [str]}
    UD9Service().predict(ventana)            -> {"modelo", "probabilidad", "umbral", "alerta"}
    UD9Service().auditoria_regiones()        -> [{"entrenado_en", "probado_en", "f1", "auc"}] | None
"""

from __future__ import annotations

import numpy as np

from backend.config import SEED

VENTANA_DIAS = 30
CARACTERISTICAS = ("temperatura", "humedad", "viento", "lluvia")
REGIONES = ("Bejaia", "Sidi Bel-Abbes")


class UD9Service:
    nombre = "ud9_sequences"

    def __init__(self) -> None:
        self.modo = "stub"
        self.mejor_modelo = "gru"
        self._umbral = 0.5
        self._ventanas: dict | None = None

    def ventanas_prueba(self) -> dict:
        if self._ventanas is None:
            rng = np.random.default_rng(SEED)
            n = 24
            calor = rng.uniform(0, 1, n)
            x = np.empty((n, VENTANA_DIAS, len(CARACTERISTICAS)), dtype=np.float32)
            for i in range(n):
                dias = np.arange(VENTANA_DIAS)
                x[i, :, 0] = 20 + 15 * calor[i] + rng.normal(0, 1.5, VENTANA_DIAS) + 0.05 * dias
                x[i, :, 1] = 80 - 50 * calor[i] + rng.normal(0, 4, VENTANA_DIAS)
                x[i, :, 2] = 10 + 10 * rng.random(VENTANA_DIAS)
                x[i, :, 3] = np.clip(rng.exponential(1.5 * (1 - calor[i]), VENTANA_DIAS) - 0.5, 0, None)
            self._ventanas = {
                "X": x,
                "y": (calor > 0.5).astype(int),
                "caracteristicas": list(CARACTERISTICAS),
                "region": [REGIONES[i % 2] for i in range(n)],
            }
        return self._ventanas

    def predict(self, ventana: np.ndarray) -> dict:
        ventana = np.asarray(ventana, dtype=np.float32)
        calor = (ventana[:, 0].mean() - 20) / 15 - (ventana[:, 1].mean() - 30) / 50
        probabilidad = float(1 / (1 + np.exp(-4 * (calor - 0.5))))
        return {
            "modelo": self.mejor_modelo,
            "probabilidad": probabilidad,
            "umbral": self._umbral,
            "alerta": probabilidad >= self._umbral,
        }

    def auditoria_regiones(self) -> list[dict] | None:
        return None

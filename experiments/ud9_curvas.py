"""Dibuja las curvas de entrenamiento de UD9 (RNN, Bi-LSTM y GRU).

Uso (desde la raiz):  python experiments/ud9_curvas.py

Lee los historiales ya guardados en experiments/sequences/secuencial_{rnn,bilstm,gru}.json
y escribe experiments/figures/ud9_curvas_h2.png. No entrena ni toca la particion de prueba.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.config import EXPERIMENTS_ROOT, FIGURES_ROOT

MODELOS = {"rnn": "RNN", "bilstm": "Bi-LSTM", "gru": "GRU"}
COLORES = {"rnn": "#1f77b4", "bilstm": "#ff7f0e", "gru": "#2ca02c"}


def cargar_historiales(directorio: Path = EXPERIMENTS_ROOT / "sequences") -> dict[str, dict]:
    return {
        clave: json.loads((directorio / f"secuencial_{clave}.json").read_text(encoding="utf-8"))
        for clave in MODELOS
    }


def figura_curvas(historiales: dict[str, dict], destino: Path) -> None:
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.2))
    for clave, historial in historiales.items():
        epocas = historial["epoca"]
        color = COLORES[clave]
        nombre = MODELOS[clave]
        mejor = historial["config"]["mejor_epoca"]
        ejes[0].plot(epocas, historial["loss_train"], color=color, label=nombre)
        ejes[1].plot(epocas, historial["loss_val"], color=color, label=nombre)
        ejes[2].plot(epocas, historial["metrica_val"], color=color, label=nombre)
        for eje in ejes:
            eje.axvline(mejor, color=color, ls=":", lw=1)

    ejes[0].set_title("Pérdida de entrenamiento")
    ejes[1].set_title("Pérdida de validación")
    ejes[2].set_title("F1 en validación (umbral 0.5)")
    for eje in ejes:
        eje.set_xlabel("Época")
        eje.grid(alpha=0.3)
        eje.legend(fontsize=8)
    ejes[0].set_ylabel("BCE con peso de clase")
    ejes[1].set_ylabel("BCE con peso de clase")
    ejes[2].set_ylabel("F1")
    fig.suptitle(
        "UD9 · RNN vs Bi-LSTM vs GRU (ventanas de 30 días, 172 de entrenamiento y 36 de validación)."
        " Línea punteada: mejor época por pérdida de validación"
    )
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def main() -> None:
    destino = FIGURES_ROOT / "ud9_curvas_h2.png"
    figura_curvas(cargar_historiales(), destino)
    print(f"Figura guardada en {destino}")


if __name__ == "__main__":
    main()

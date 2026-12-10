"""Consolida experiments/ablation_summary.csv y dibuja fig_ablacion_rnap.png.

Uso (desde la raiz):  python experiments/consolidar_ablacion.py [--csv ruta] [--salida ruta]

Lee las filas que cada parte agrego al CSV, quita duplicados (gana la ultima), valida
columnas y numeros, revisa los historiales experiments/<modelo>.json y dibuja una figura
con una grafica por metrica. No entrena nada y solo muestra cifras reales del CSV.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.ablation import ABLATION_PATH, merge_rows, read_ablation, write_ablation
from backend.config import EXPERIMENTS_ROOT, FIGURES_ROOT

HISTORY_KEYS = {"config", "epoca", "loss_train", "loss_val", "metrica_val", "tiempo_s",
                "parametros_totales", "parametros_entrenables"}
UNIT_COLORS = {"UD6": "#1f77b4", "UD7": "#ff7f0e", "UD8": "#2ca02c", "UD9": "#d62728"}
FIGURE_NAME = "fig_ablacion_rnap.png"


def check_histories(directory: Path = EXPERIMENTS_ROOT) -> list[str]:
    """Devuelve avisos sobre historiales que no siguen el contrato de la seccion 4."""
    avisos = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            avisos.append(f"{path.name}: no es JSON valido")
            continue
        faltan = HISTORY_KEYS - set(data if isinstance(data, dict) else [])
        if faltan:
            avisos.append(f"{path.name}: faltan llaves {sorted(faltan)}")
    return avisos


def draw_figure(rows: list[dict], output: Path) -> None:
    metrics = sorted({row["Metrica_Test_Nombre"] for row in rows})
    panels = len(metrics) + 1
    columns = min(3, panels)
    grid_rows = -(-panels // columns)
    fig, axes = plt.subplots(grid_rows, columns, figsize=(4.6 * columns, 3.6 * grid_rows), squeeze=False)
    flat = axes.ravel()
    for ax, metric in zip(flat, metrics):
        subset = [r for r in rows if r["Metrica_Test_Nombre"] == metric]
        values = [r["Metrica_Test_Valor"] for r in subset]
        bars = ax.bar(range(len(subset)), values, color=[UNIT_COLORS.get(r["Unidad"], "#777") for r in subset])
        ax.bar_label(bars, fmt="%.3g", fontsize=8)
        ax.set_xticks(range(len(subset)), [r["Modelo"] for r in subset], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{metric} en prueba")
    percent_ax = flat[len(metrics)]
    models = {}
    for row in rows:
        models.setdefault((row["Unidad"], row["Modelo"]), row)
    items = list(models.values())
    bars = percent_ax.bar(range(len(items)), [r["Pct_Params_Entrenables"] for r in items],
                          color=[UNIT_COLORS.get(r["Unidad"], "#777") for r in items])
    percent_ax.bar_label(bars, fmt="%.3g", fontsize=8)
    percent_ax.set_xticks(range(len(items)), [r["Modelo"] for r in items], rotation=30, ha="right", fontsize=8)
    percent_ax.set_title("% de parametros entrenables")
    for ax in flat[:panels]:
        ax.margins(y=0.15)
    for ax in flat[panels:]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in UNIT_COLORS.values()]
    fig.legend(handles, UNIT_COLORS, loc="lower center", ncol=len(UNIT_COLORS), frameon=False)
    fig.suptitle("Ablacion RNAP - Equipo 2")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ABLATION_PATH)
    parser.add_argument("--salida", type=Path, default=FIGURES_ROOT / FIGURE_NAME)
    args = parser.parse_args()

    rows = merge_rows(read_ablation(args.csv))
    if not rows:
        print(f"{args.csv} no existe o esta vacio: nada que consolidar.")
        return 1
    write_ablation(rows, args.csv)
    for aviso in check_histories(args.csv.parent):
        print("AVISO", aviso)
    draw_figure(rows, args.salida)
    print(f"{len(rows)} filas consolidadas en {args.csv}; figura en {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

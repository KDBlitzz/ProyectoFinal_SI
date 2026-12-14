"""Consolida experiments/ablation_summary.csv y dibuja fig_ablacion_rnap.png.

Uso (desde la raiz):  python experiments/consolidar_ablacion.py [--csv ruta] [--salida ruta]

Junta las filas de prueba que cada parte exporta (experiments/ud6_ablation.csv,
ud7_ablation.csv, ud8_ablation.csv y experiments/sequences/tabla_ablacion_secuencial.csv de
la Parte 4), las une con las que ya tenga ablation_summary.csv (ganan las de las partes),
quita duplicados, valida columnas y numeros, revisa los historiales y dibuja la figura.
No entrena ni evalua nada: solo lee cifras que cada responsable ya genero en la prueba.
Sale con codigo 1 si falta alguna parte, salvo que se pase --parcial.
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

from backend.ablation import ABLATION_PATH, collect_part_rows, collect_validation_rows, merge_rows, read_ablation, write_ablation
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
        if not isinstance(data, dict) or "epoca" not in data:
            continue  # reportes de val/test y el formato propio de UD8 no son historiales de la plantilla
        faltan = HISTORY_KEYS - set(data)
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
        ax.set_title(f"{metric[:-4]} (validación)" if metric.endswith("_val") else f"{metric} en prueba")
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
    parser.add_argument("--raiz", type=Path, default=EXPERIMENTS_ROOT, help="carpeta con los CSV de cada parte")
    parser.add_argument("--provisional-validacion", action="store_true",
                        help="Hito 2: tabla inicial con metricas de VALIDACION (nombres con sufijo _val) mas las "
                             "filas de prueba que ya existan")
    parser.add_argument("--parcial", action="store_true", help="escribe el CSV aunque falte alguna parte")
    args = parser.parse_args()

    if args.provisional_validacion:
        validacion, estado_val = collect_validation_rows(args.raiz)
        de_partes, estado = collect_part_rows(args.raiz)
        de_partes = validacion + de_partes
        print("TABLA PROVISIONAL: las metricas con sufijo _val son de validacion, no de prueba.")
        estado = {u: ("validacion: " + estado_val.get(u, "FALTA")) + f" | prueba: {estado[u]}" for u in estado}
        args.parcial = True  # la prueba completa llega en el Hito 3
    else:
        de_partes, estado = collect_part_rows(args.raiz)
    for unidad, detalle in estado.items():
        print(f"  {unidad}: {detalle}")
    faltan = [u for u, d in estado.items() if d == "FALTA" or d.startswith("validacion: FALTA")]
    if faltan and not args.parcial:
        print(f"Faltan las filas de {', '.join(faltan)}. Pidele a cada responsable que corra su evaluacion "
              "de prueba (una sola vez) y suba su CSV; o usa --parcial para un borrador.")
        return 1

    existentes = read_ablation(args.csv)
    rows = merge_rows(existentes + de_partes)
    if not rows:
        print("No hay filas que consolidar.")
        return 1
    write_ablation(rows, args.csv)
    for aviso in check_histories(args.raiz):
        print("AVISO", aviso)
    draw_figure(rows, args.salida)
    print(f"{len(rows)} filas en {args.csv}; figura en {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

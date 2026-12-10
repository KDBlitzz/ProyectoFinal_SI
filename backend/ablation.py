"""Lectura y validacion de experiments/ablation_summary.csv (sin interfaz, sin entrenar)."""

from __future__ import annotations

import csv
from pathlib import Path

from backend.config import EXPERIMENTS_ROOT

ABLATION_PATH = EXPERIMENTS_ROOT / "ablation_summary.csv"
ABLATION_COLUMNS = (
    "Unidad",
    "Modelo",
    "Params_Entrenables",
    "Pct_Params_Entrenables",
    "Tiempo_Entreno_s",
    "Metrica_Test_Nombre",
    "Metrica_Test_Valor",
)
NUMERIC_COLUMNS = ("Params_Entrenables", "Pct_Params_Entrenables", "Tiempo_Entreno_s", "Metrica_Test_Valor")


def read_ablation(path: Path = ABLATION_PATH) -> list[dict]:
    """Devuelve las filas con las columnas numericas convertidas a float.

    Si el archivo no existe devuelve una lista vacia; si le faltan columnas, ValueError.
    """
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = [c for c in ABLATION_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name} no tiene las columnas: {', '.join(missing)}")
        rows = []
        for line, row in enumerate(reader, start=2):
            for column in NUMERIC_COLUMNS:
                try:
                    row[column] = float(row[column])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path.name}, linea {line}: '{column}' no es numerico") from error
            rows.append(row)
    return rows


def write_ablation(rows: list[dict], path: Path = ABLATION_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=ABLATION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def merge_rows(rows: list[dict]) -> list[dict]:
    """Quita duplicados (Unidad, Modelo, Metrica_Test_Nombre): gana la ultima fila."""
    merged: dict[tuple, dict] = {}
    for row in rows:
        merged[(row["Unidad"], row["Modelo"], row["Metrica_Test_Nombre"])] = row
    return list(merged.values())

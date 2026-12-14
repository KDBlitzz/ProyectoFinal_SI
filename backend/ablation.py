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


# --- Recoleccion de las filas que entrega cada parte -----------------------------------
FUENTES_DIRECTAS = {
    "UD6": "ud6_ablation.csv",
    "UD7": "ud7_ablation.csv",
    "UD8": "ud8_ablation.csv",
    "UD9": "ud9_ablation.csv",
}
FUENTE_UD9 = Path("sequences") / "tabla_ablacion_secuencial.csv"


def _filas_ud9(path: Path) -> list[dict]:
    """Convierte la tabla de la Parte 4 (una fila por modelo) a filas de la plantilla."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        requeridas = {"modelo", "parametros", "tiempo_s", "f1_test", "auc_test"}
        faltan = requeridas - set(reader.fieldnames or [])
        if faltan:
            raise ValueError(f"{path.name} no tiene las columnas: {', '.join(sorted(faltan))}")
        filas = []
        for row in reader:
            for nombre, columna in (("F1", "f1_test"), ("AUC", "auc_test")):
                valor = row[columna].strip()
                if valor.casefold() in {"", "nan", "none"}:
                    continue  # el AUC no existe si la particion tiene una sola clase
                filas.append(
                    {
                        "Unidad": "UD9",
                        "Modelo": row["modelo"],
                        "Params_Entrenables": float(row["parametros"]),
                        "Pct_Params_Entrenables": 100.0,  # RNN/Bi-LSTM/GRU se entrenan completas
                        "Tiempo_Entreno_s": float(row["tiempo_s"]),
                        "Metrica_Test_Nombre": nombre,
                        "Metrica_Test_Valor": float(valor),
                    }
                )
        return filas


def collect_part_rows(experiments_root: Path = EXPERIMENTS_ROOT) -> tuple[list[dict], dict[str, str]]:
    """Lee los CSV de cada parte. Devuelve (filas, estado) con estado[unidad] = archivo | 'FALTA'."""
    filas: list[dict] = []
    estado: dict[str, str] = {}
    for unidad, nombre in FUENTES_DIRECTAS.items():
        ruta = experiments_root / nombre
        if ruta.is_file():
            leidas = read_ablation(ruta)
            filas.extend(leidas)
            estado[unidad] = f"{nombre} ({len(leidas)} filas)"
        else:
            estado[unidad] = "FALTA"
    if estado["UD9"] == "FALTA":  # respaldo: la tabla propia de la Parte 4 (solo filas con cifra de prueba)
        ruta = experiments_root / FUENTE_UD9
        if ruta.is_file():
            leidas = _filas_ud9(ruta)
            filas.extend(leidas)
            estado["UD9"] = f"{FUENTE_UD9.as_posix()} ({len(leidas)} filas)"
    return filas, estado

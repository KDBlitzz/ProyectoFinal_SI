"""Auditor de la plantilla (Parte 5): revisa el repositorio y, con --zip, arma la entrega.

Uso (desde la raiz):  python auditor.py [--hito 1|2|3] [--zip salida.zip]

Hito 1 tolera que falte experiments/ablation_summary.csv; los hitos 2 y 3 lo exigen.
Termina con codigo 0 solo si todo pasa.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CARPETAS = ("data", "models", "backend", "experiments", "frontend", "docs")
MANIFEST_COLUMNAS = ("ruta", "modalidad", "split", "tamano_kb", "fuente_open_data", "licencia", "ground_truth")
ABLACION_COLUMNAS = ("Unidad", "Modelo", "Params_Entrenables", "Pct_Params_Entrenables",
                     "Tiempo_Entreno_s", "Metrica_Test_Nombre", "Metrica_Test_Valor")
LIMITE_DATA_MB = 300
PROHIBIDO_FRONTEND = ("torch.load(", ".fit(", "loss.backward()")
IMPORTS_UI = {"streamlit", "gradio"}
EXCLUIR = {"__pycache__", ".git", ".venv", "venv", ".pytest_cache", ".mypy_cache"}


def _py_files(carpeta: str) -> list[Path]:
    return [p for p in (ROOT / carpeta).rglob("*.py") if not EXCLUIR & set(p.parts)]


def _imports(path: Path) -> set[str]:
    nombres: set[str] = set()
    for nodo in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(nodo, ast.Import):
            nombres.update(a.name.split(".")[0] for a in nodo.names)
        elif isinstance(nodo, ast.ImportFrom) and nodo.module and nodo.level == 0:
            nombres.add(nodo.module.split(".")[0])
    return nombres


def revisar(hito: int) -> list[tuple[str, bool, str]]:
    resultados: list[tuple[str, bool, str]] = []

    def anotar(nombre: str, ok: bool, detalle: str = "") -> None:
        resultados.append((nombre, ok, detalle))

    faltan = [c for c in CARPETAS if not (ROOT / c).is_dir()]
    anotar("Seis carpetas oficiales", not faltan, f"faltan: {faltan}" if faltan else "")
    for archivo in ("README.md", "requirements.txt", "data/get_data.py", "data/manifest.csv",
                    "backend/config.py", "backend/pipeline.py", "frontend/app_streamlit.py"):
        anotar(f"Existe {archivo}", (ROOT / archivo).is_file())

    # Capa 1: tamano de /data
    mb = sum(p.stat().st_size for p in (ROOT / "data").rglob("*") if p.is_file()) / 1024**2
    anotar(f"/data <= {LIMITE_DATA_MB} MB", mb <= LIMITE_DATA_MB, f"{mb:.1f} MB")

    # Manifest
    manifest = ROOT / "data" / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as fuente:
            lector = csv.DictReader(fuente)
            columnas_ok = all(c in (lector.fieldnames or []) for c in MANIFEST_COLUMNAS)
            filas = list(lector) if columnas_ok else []
        anotar("manifest.csv con columnas del auditor", columnas_ok)
        if columnas_ok:
            anotar("manifest: fuente y licencia en todas las filas",
                   all(f["fuente_open_data"] and f["licencia"] for f in filas))
            anotar("manifest: splits train/val/test presentes",
                   {"train", "val", "test"} <= {f["split"] for f in filas})
            anotar("manifest: las rutas existen", all((ROOT / f["ruta"]).is_file() for f in filas),
                   f"{sum(not (ROOT / f['ruta']).is_file() for f in filas)} faltantes")
            por_split: dict[str, set[str]] = {}
            for f in filas:
                por_split.setdefault(f["split"], set()).add(Path(f["ruta"]).name)
            solapes = (por_split.get("train", set()) & por_split.get("val", set())
                       | por_split.get("train", set()) & por_split.get("test", set())
                       | por_split.get("val", set()) & por_split.get("test", set()))
            anotar("Sin fuga: ningun archivo en dos splits", not solapes, f"{len(solapes)} repetidos")

    # Capa 2: sin UI
    infractores = [str(p.relative_to(ROOT)) for p in _py_files("backend") if IMPORTS_UI & _imports(p)]
    anotar("Capa 2: /backend no importa streamlit ni gradio", not infractores, ", ".join(infractores))
    absolutas = [str(p.relative_to(ROOT)) for p in _py_files("backend")
                 if re.search(r"""["'](?:[A-Za-z]:[\\/]|/(?:home|Users|content|mnt)/)""", p.read_text(encoding="utf-8"))]
    anotar("Capa 2: sin rutas absolutas en /backend", not absolutas, ", ".join(absolutas))

    # Capa 3: sin entrenamiento ni checkpoints
    prohibidos = []
    for p in _py_files("frontend"):
        texto = p.read_text(encoding="utf-8")
        prohibidos += [f"{p.relative_to(ROOT)}: {t}" for t in PROHIBIDO_FRONTEND if t in texto]
    anotar("Capa 3: /frontend sin torch.load, .fit ni backward", not prohibidos, "; ".join(prohibidos))

    # Semilla
    config = (ROOT / "backend" / "config.py").read_text(encoding="utf-8") if (ROOT / "backend" / "config.py").is_file() else ""
    datasets = (ROOT / "data" / "datasets.py").read_text(encoding="utf-8") if (ROOT / "data" / "datasets.py").is_file() else ""
    anotar("SEED = 42", "SEED = 42" in datasets and "SEED" in config)

    # Ablacion
    ablacion = ROOT / "experiments" / "ablation_summary.csv"
    if ablacion.is_file():
        with ablacion.open(encoding="utf-8-sig", newline="") as fuente:
            columnas = csv.DictReader(fuente).fieldnames or []
        anotar("ablation_summary.csv con las columnas de la plantilla", all(c in columnas for c in ABLACION_COLUMNAS))
    else:
        anotar("ablation_summary.csv", hito == 1, "no existe (permitido en el Hito 1)" if hito == 1 else "falta")
    return resultados


def armar_zip(destino: Path) -> int:
    destino = destino.resolve()
    contados = 0
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as zf:
        for ruta in sorted(ROOT.rglob("*")):
            if not ruta.is_file() or EXCLUIR & set(ruta.relative_to(ROOT).parts) or ruta == destino:
                continue
            if ruta.suffix == ".zip" or ruta.suffix == ".rar":
                continue
            zf.write(ruta, ruta.relative_to(ROOT).as_posix())
            contados += 1
    return contados


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hito", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--zip", type=Path, help="si todo pasa, arma este .zip")
    args = parser.parse_args()

    resultados = revisar(args.hito)
    for nombre, ok, detalle in resultados:
        print(f"[{'OK' if ok else 'FALLA'}] {nombre}" + (f" ({detalle})" if detalle else ""))
    if not all(ok for _, ok, _ in resultados):
        print("\nAuditor en rojo: corrige antes de entregar.")
        return 1
    print("\nAuditor en verde.")
    if args.zip:
        print(f"{armar_zip(args.zip)} archivos en {args.zip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Descarga los checkpoints listados en models/manifest_models.json que falten en models/.

Uso, desde la raíz del repositorio:
    python models/descargar_modelos.py            # solo los que faltan o no coinciden
    python models/descargar_modelos.py --todos    # también los que ya están en el repositorio

Cada archivo se verifica por tamaño y SHA-256 antes de quedar en models/. Si la descarga no
coincide, se borra y el script termina con error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RAIZ_MODELOS = Path(__file__).resolve().parent
MANIFIESTO = RAIZ_MODELOS / "manifest_models.json"


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def correcto(ruta: Path, entrada: dict) -> bool:
    return ruta.is_file() and ruta.stat().st_size == entrada["bytes"] and sha256(ruta) == entrada["sha256"]


def descargar(entrada: dict) -> None:
    destino = RAIZ_MODELOS / entrada["archivo"]
    temporal = destino.with_suffix(destino.suffix + ".parcial")
    print(f"Descargando {entrada['archivo']} ({entrada['bytes'] / 2**20:.1f} MB)...")
    with urllib.request.urlopen(entrada["url"]) as respuesta, temporal.open("wb") as salida:
        leidos = 0
        while bloque := respuesta.read(1 << 20):
            salida.write(bloque)
            leidos += len(bloque)
            print(f"\r  {leidos / 2**20:7.1f} / {entrada['bytes'] / 2**20:.1f} MB", end="", flush=True)
    print()
    if not correcto(temporal, entrada):
        temporal.unlink(missing_ok=True)
        raise SystemExit(f"{entrada['archivo']}: el tamaño o el SHA-256 no coinciden con el manifiesto.")
    temporal.replace(destino)
    print(f"  OK: {destino.relative_to(RAIZ_MODELOS.parent).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--todos", action="store_true", help="Revisa también los checkpoints versionados.")
    args = parser.parse_args()
    entradas = json.loads(MANIFIESTO.read_text(encoding="utf-8"))["modelos"]
    for entrada in entradas:
        if entrada["en_repositorio"] and not args.todos:
            continue
        ruta = RAIZ_MODELOS / entrada["archivo"]
        if correcto(ruta, entrada):
            print(f"Ya está y coincide: {entrada['archivo']}")
            continue
        descargar(entrada)


if __name__ == "__main__":
    sys.exit(main())

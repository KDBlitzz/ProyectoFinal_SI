"""UD7 · Hito 3: evaluación única en el conjunto de prueba y filas de la ablación (Parte 2).

Evalúa en `test` los checkpoints de UD7 que existan en models/ (Full Fine-Tuning y LoRA
r = 4, 8, 16), con exactitud, F1 macro, F1 por clase, matriz de confusión y los errores con
más confianza. Toma los parámetros y los tiempos de los historiales de entrenamiento.

El conjunto de prueba se usa una sola vez: el script se niega a correr sin --confirmar y, si
ya existe experiments/ud7_test.json, se niega a repetir la evaluación sin --repetir.

Uso, desde la raíz del repositorio y con los modelos ya cerrados:
    python experiments/ud7_evaluar_test.py --confirmar

Salidas:
    experiments/ud7_test.json                 métricas, F1 por clase, matrices y errores
    experiments/ud7_ablation.csv              filas con las columnas de ablation_summary.csv
    experiments/figures/ud7_test_confusion.png
    experiments/figures/ud7_test_fallos.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.ablation import ABLATION_COLUMNS  # noqa: E402
from backend.config import (  # noqa: E402
    CLASS_NAMES, DEVICE, EXPERIMENTS_ROOT, FIGURES_ROOT, MODELS_ROOT, PROJECT_ROOT, SEED, fix_seed,
)
from backend.services.ud7_transfer_lora import (  # noqa: E402
    RANGOS_LORA,
    construir_vit,
    inyectar_lora,
    normalizacion_backbone,
    ruta_checkpoint,
    tamano_entrada,
)
from data.datasets import build_eurosat_dataloaders  # noqa: E402

N_FALLOS = 12


def variantes(raiz_modelos: Path) -> list[dict]:
    """Variantes con checkpoint y su historial de entrenamiento."""
    candidatas = [{"clave": "vit_full_ft", "modelo": "ViT-B/16 Full FT", "lora": False, "r": None}]
    candidatas += [{"clave": f"vit_lora_r{r}", "modelo": f"ViT-B/16 LoRA r={r}", "lora": True, "r": r} for r in RANGOS_LORA]
    encontradas = []
    for v in candidatas:
        ckpt = ruta_checkpoint(v["lora"], v["r"] or 8, raiz_modelos)
        hist = EXPERIMENTS_ROOT / f"ud7_{v['clave']}.json"
        if ckpt.is_file():
            if not hist.is_file():
                raise FileNotFoundError(f"Existe {ckpt.name} pero falta su historial {hist.name}.")
            encontradas.append({**v, "ckpt": ckpt, "historial": json.loads(hist.read_text(encoding="utf-8"))})
    return encontradas


def cargar(v: dict) -> torch.nn.Module:
    estado = torch.load(v["ckpt"], map_location="cpu")
    if v["lora"]:
        modelo = inyectar_lora(construir_vit(preentrenado=True), r=v["r"])
        faltan, sobran = modelo.load_state_dict(estado, strict=False)
        faltan_propias = [k for k in faltan if "lora_" in k or k.startswith("head.")]
        if faltan_propias or sobran:
            raise RuntimeError(f"{v['ckpt'].name} no coincide con LoRA r={v['r']}: faltan {faltan_propias}, sobran {sobran}")
    else:
        modelo = construir_vit(preentrenado=False)
        modelo.load_state_dict(estado)
    return modelo.to(DEVICE).eval()


@torch.no_grad()
def predecir(modelo, loader):
    probs, etiquetas = [], []
    for x, y in loader:
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits = modelo(x.to(DEVICE))
        probs.append(torch.softmax(logits.float(), 1).cpu())
        etiquetas.append(y)
    return torch.cat(probs).numpy(), torch.cat(etiquetas).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--confirmar", action="store_true", help="Confirma que los modelos ya están cerrados.")
    parser.add_argument("--repetir", action="store_true", help="Permite volver a evaluar si ya existe ud7_test.json.")
    args = parser.parse_args()

    ruta_json = EXPERIMENTS_ROOT / "ud7_test.json"
    if not args.confirmar:
        raise SystemExit("La prueba se evalúa una sola vez, con los modelos cerrados. Repite con --confirmar.")
    if ruta_json.is_file() and not args.repetir:
        raise SystemExit(f"{ruta_json.name} ya existe: la prueba ya se evaluó. Usa --repetir solo si es imprescindible.")

    lista = variantes(MODELS_ROOT)
    if not lista:
        raise SystemExit("No hay checkpoints de UD7 en models/. Primero corre el notebook de entrenamiento.")

    fix_seed(SEED)
    referencia = construir_vit(preentrenado=False)
    lado, normalizacion = tamano_entrada(referencia), normalizacion_backbone(referencia)
    del referencia
    loader = build_eurosat_dataloaders(image_size=lado, normalization=normalizacion, augment_train=False,
                                       batch_size=32, seed=SEED)["test"]
    rutas = [str(p) for p, _ in loader.dataset._samples]

    informe = {"split": "test", "fecha": datetime.now().isoformat(timespec="seconds"),
               "dispositivo": str(DEVICE), "n_imagenes": len(rutas), "clases": list(CLASS_NAMES), "resultados": {}}
    filas, fallos_por_modelo = [], {}
    for v in lista:
        modelo = cargar(v)
        probs, y = predecir(modelo, loader)
        pred = probs.argmax(1)
        h = v["historial"]
        entrenables = max(h["parametros_entrenables"])
        total = h["parametros_totales"]
        tiempos = h["tiempo_s"]
        errores = np.flatnonzero(pred != y)
        peores = errores[np.argsort(-probs[errores, pred[errores]])][:N_FALLOS]
        resultado = {
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "f1_macro": round(float(f1_score(y, pred, average="macro")), 4),
            "f1_por_clase": dict(zip(CLASS_NAMES, np.round(f1_score(y, pred, average=None), 4).tolist())),
            "matriz_confusion": confusion_matrix(y, pred, labels=list(range(len(CLASS_NAMES)))).tolist(),
            "parametros_entrenables": entrenables,
            "parametros_totales": total,
            "pct_entrenables": round(100 * entrenables / total, 4),
            "epocas": len(tiempos),
            "tiempo_total_s": round(float(sum(tiempos)), 1),
            "tiempo_por_epoca_s": round(float(np.mean(tiempos)), 2),
            "gpu_entrenamiento": h["config"].get("gpu"),
            "mejor_epoca_val": h.get("mejor_epoca"),
            "errores_mas_confiados": [
                {"ruta": Path(rutas[i]).relative_to(PROJECT_ROOT).as_posix(),
                 "real": CLASS_NAMES[y[i]], "predicha": CLASS_NAMES[pred[i]], "confianza": round(float(probs[i, pred[i]]), 4)}
                for i in peores
            ],
        }
        informe["resultados"][v["clave"]] = resultado
        fallos_por_modelo[v["modelo"]] = [(rutas[i], CLASS_NAMES[y[i]], CLASS_NAMES[pred[i]], float(probs[i, pred[i]])) for i in peores]
        for nombre, valor in (("F1_macro", resultado["f1_macro"]), ("Accuracy", resultado["accuracy"])):
            filas.append(dict(zip(ABLATION_COLUMNS, ("UD7", v["modelo"], entrenables, resultado["pct_entrenables"],
                                                    resultado["tiempo_total_s"], nombre, valor))))
        print(f"test · {v['modelo']}: acc {resultado['accuracy']:.4f} · F1 macro {resultado['f1_macro']:.4f} · "
              f"{resultado['pct_entrenables']:.2f} % entrenable · {resultado['tiempo_por_epoca_s']:.1f} s/época")
        del modelo
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    ruta_json.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    ruta_csv = EXPERIMENTS_ROOT / "ud7_ablation.csv"
    with ruta_csv.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=ABLATION_COLUMNS)
        escritor.writeheader()
        escritor.writerows(filas)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    n = len(lista)
    fig, ejes = plt.subplots(1, n, figsize=(5.6 * n, 5.2), squeeze=False)
    for eje, v in zip(ejes[0], lista):
        m = np.array(informe["resultados"][v["clave"]]["matriz_confusion"])
        eje.imshow(m, cmap="Greens")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if m[i, j]:
                    eje.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                             color="white" if m[i, j] > m.max() / 2 else "black")
        eje.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=60, ha="right", fontsize=7)
        eje.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=7)
        eje.set_xlabel("Predicha"); eje.set_ylabel("Real")
        r = informe["resultados"][v["clave"]]
        eje.set_title(f"{v['modelo']}\nacc {r['accuracy']:.3f} · F1 macro {r['f1_macro']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "ud7_test_confusion.png", dpi=150)
    plt.close(fig)

    columnas = 6
    fig = plt.figure(figsize=(columnas * 2.1, n * 2 * 2.5), layout="constrained")
    for sub, (nombre, casos) in zip(np.atleast_1d(fig.subfigures(n, 1)), fallos_por_modelo.items()):
        sub.suptitle(f"{nombre} · errores con más confianza (real → predicha)", fontsize=10, weight="bold")
        ejes = sub.subplots(2, columnas)
        for k, eje in enumerate(ejes.ravel()):
            eje.axis("off")
            if k < len(casos):
                ruta, real, predicha, conf = casos[k]
                eje.imshow(Image.open(ruta).convert("RGB"))
                eje.set_title(f"{real} → {predicha}\n{conf:.2f}", fontsize=7)
    fig.savefig(FIGURES_ROOT / "ud7_test_fallos.png", dpi=150)
    plt.close(fig)
    print(f"Salidas: {ruta_json.name}, {ruta_csv.name}, figures/ud7_test_confusion.png, figures/ud7_test_fallos.png")


if __name__ == "__main__":
    main()

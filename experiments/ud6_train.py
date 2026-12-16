"""UD6 · Entrena la CNN residual desde cero y genera la evidencia del Hito 2.

Responsable: Diego Lara (Parte 1).

Uso, desde la raíz del repositorio:

    python -m experiments.ud6_train                 entrena, valida y guarda todo
    python -m experiments.ud6_train --smoke         prueba rápida: 1 época y pocos lotes
    python -m experiments.ud6_train --evaluar-test  Hito 3: evalúa UNA vez en la prueba sellada
    python -m experiments.ud6_train --fallos        Hito 3: Grad-CAM de los fallos de prueba ya registrados

El entrenamiento usa la partición compartida (data/manifest.csv, 1 800 / 600 / 600) y los
cargadores de data/datasets.py. La media y la desviación de cada canal se calculan solo con
las imágenes de entrenamiento. Después de cada época se mide en validación y se conserva la
época con mejor F1 macro. La partición de prueba no participa aquí: solo la abre
--evaluar-test, que no entrena nada.

Archivos que deja el entrenamiento:
    models/ud6_cnn.pt y models/ud6_cnn.json        pesos y arquitectura
    experiments/ud6_cnn.json                       historial por época
    experiments/ud6_tabla_h2_validacion.csv        tabla inicial en validación
    experiments/ud6_val.json                       F1 por clase, matriz de confusión y fallos
    experiments/figures/ud6_curvas_h2.png          curvas de pérdida, exactitud y F1 macro
    experiments/figures/ud6_confusion_val.png      matriz de confusión en validación
    experiments/figures/ud6_gradcam_val.png        Grad-CAM de una imagen por clase
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from torch.optim.lr_scheduler import OneCycleLR  # noqa: E402

from backend.ablation import ABLATION_COLUMNS  # noqa: E402
from backend.config import (  # noqa: E402
    CLASS_NAMES,
    EXPERIMENTS_ROOT,
    FIGURES_ROOT,
    IMG_SIZE_CNN,
    PROJECT_ROOT,
    SEED,
    fix_seed,
)
from backend.services.ud6_cnn import (  # noqa: E402
    ANCHOS,
    DROPOUT_P,
    NOMBRE_MODELO,
    calcular_gradcam,
    cargar_modelo,
    construir_cnn,
    contar_parametros,
    guardar_modelo,
    preparar_imagen,
)
from data.datasets import EuroSATDataset, build_eurosat_dataloaders  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
CRITERIO = nn.CrossEntropyLoss()
ETIQUETAS = list(range(len(CLASS_NAMES)))


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def estadisticas_de_entrenamiento() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Media y desviación estándar por canal, calculadas SOLO con train (sin aumento)."""
    datos = EuroSATDataset(split="train", image_size=IMG_SIZE_CNN, augment=False)
    suma = torch.zeros(3, dtype=torch.float64)
    suma_cuadrados = torch.zeros(3, dtype=torch.float64)
    for i in range(len(datos)):
        imagen = datos[i][0].double()
        suma += imagen.mean(dim=(1, 2))
        suma_cuadrados += (imagen**2).mean(dim=(1, 2))
    media = suma / len(datos)
    desv = (suma_cuadrados / len(datos) - media**2).sqrt()
    return tuple(round(float(v), 4) for v in media), tuple(round(float(v), 4) for v in desv)


def _sincronizar() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Motor de entrenamiento y evaluación
# ---------------------------------------------------------------------------
@torch.no_grad()
def predecir(modelo: nn.Module, loader, usar_amp: bool, max_lotes: int | None = None) -> dict:
    """Recorre un loader en modo evaluación y devuelve etiquetas, predicciones y confianza."""
    modelo.eval()
    perdida, reales, predichas, confianzas = 0.0, [], [], []
    for i, (x, y) in enumerate(loader):
        if max_lotes and i >= max_lotes:
            break
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=usar_amp):
            logits = modelo(x)
        logits = logits.float()
        perdida += CRITERIO(logits, y).item() * len(y)
        probabilidades = torch.softmax(logits, dim=1)
        reales.append(y.cpu())
        predichas.append(probabilidades.argmax(1).cpu())
        confianzas.append(probabilidades.max(1).values.cpu())
    y_real = torch.cat(reales).numpy()
    y_pred = torch.cat(predichas).numpy()
    return {
        "loss": perdida / len(y_real),
        "acc": float(accuracy_score(y_real, y_pred)),
        "f1_macro": float(f1_score(y_real, y_pred, average="macro", labels=ETIQUETAS, zero_division=0)),
        "y_real": y_real,
        "y_pred": y_pred,
        "confianza": torch.cat(confianzas).numpy(),
    }


def entrenar(config: dict, loaders: dict) -> tuple[nn.Module, dict, dict]:
    """Bucle explícito de entrenamiento. Devuelve (modelo, historial, mejor estado)."""
    fix_seed(config["seed"])
    modelo = construir_cnn(anchos=tuple(config["anchos"]), dropout_p=config["dropout_p"]).to(DEVICE)
    conteo = contar_parametros(modelo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=config["lr_max"], weight_decay=config["weight_decay"])
    pasos = min(len(loaders["train"]), config["max_lotes"] or len(loaders["train"]))
    scheduler = OneCycleLR(optimizador, max_lr=config["lr_max"], epochs=config["epocas"], steps_per_epoch=pasos)
    escalador = torch.amp.GradScaler(DEVICE.type, enabled=config["amp_fp16"])

    historial = {
        "modelo": NOMBRE_MODELO,
        "config": config,
        "metrica_val_nombre": "F1_macro",
        "epoca": [], "loss_train": [], "acc_train": [], "loss_val": [], "acc_val": [],
        "metrica_val": [], "tiempo_s": [], "lr": [],
        "parametros_totales": conteo["parametros_totales"],
        "parametros_entrenables": conteo["parametros_entrenables"],
    }
    mejor = {"f1": -1.0, "epoca": None, "estado": None}

    for epoca in range(1, config["epocas"] + 1):
        modelo.train()
        perdida, aciertos, vistos = 0.0, 0, 0
        _sincronizar()
        inicio = time.perf_counter()  # tiempo_s cuenta solo el entrenamiento, sin la validación
        for i, (x, y) in enumerate(loaders["train"]):
            if config["max_lotes"] and i >= config["max_lotes"]:
                break
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizador.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=config["amp_fp16"]):
                logits = modelo(x)
                loss = CRITERIO(logits, y)
            escalador.scale(loss).backward()
            escalador.step(optimizador)
            escalador.update()
            scheduler.step()
            perdida += loss.item() * len(y)
            aciertos += (logits.argmax(1) == y).sum().item()
            vistos += len(y)
        _sincronizar()
        segundos = time.perf_counter() - inicio
        val = predecir(modelo, loaders["val"], config["amp_fp16"], config["max_lotes"])

        historial["epoca"].append(epoca)
        historial["loss_train"].append(perdida / vistos)
        historial["acc_train"].append(aciertos / vistos)
        historial["loss_val"].append(val["loss"])
        historial["acc_val"].append(val["acc"])
        historial["metrica_val"].append(val["f1_macro"])
        historial["tiempo_s"].append(round(segundos, 2))
        historial["lr"].append(optimizador.param_groups[0]["lr"])
        if val["f1_macro"] > mejor["f1"]:
            mejor = {
                "f1": val["f1_macro"],
                "epoca": epoca,
                "estado": {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()},
            }
        print(
            f"Época {epoca:>2}/{config['epocas']} | loss train {perdida / vistos:.4f} | "
            f"loss val {val['loss']:.4f} | acc val {val['acc']:.4f} | F1 val {val['f1_macro']:.4f} | "
            f"{segundos:.1f} s"
        )

    historial["mejor_epoca"] = mejor["epoca"]
    modelo.load_state_dict(mejor["estado"])
    return modelo, historial, mejor


# ---------------------------------------------------------------------------
# Figuras y reportes
# ---------------------------------------------------------------------------
def figura_curvas(historial: dict, destino: Path) -> None:
    epocas = historial["epoca"]
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.2))
    ejes[0].plot(epocas, historial["loss_train"], "--", label="train")
    ejes[0].plot(epocas, historial["loss_val"], "-", label="validación")
    ejes[0].set_title("Pérdida (entropía cruzada)")
    ejes[1].plot(epocas, historial["acc_train"], "--", label="train")
    ejes[1].plot(epocas, historial["acc_val"], "-", label="validación")
    ejes[1].set_title("Exactitud")
    ejes[2].plot(epocas, historial["metrica_val"], "o-", label="validación")
    ejes[2].set_title("F1 macro en validación")
    for eje in ejes:
        eje.axvline(historial["mejor_epoca"], color="gray", ls=":", lw=1, label="mejor época")
        eje.set_xlabel("Época")
        eje.grid(alpha=0.3)
        eje.legend(fontsize=8)
    fig.suptitle("UD6 · CNN residual desde cero (EuroSAT, 1 800 imágenes de entrenamiento)")
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def figura_confusion(matriz: np.ndarray, titulo: str, destino: Path) -> None:
    fig, eje = plt.subplots(figsize=(7.5, 6.5))
    imagen = eje.imshow(matriz, cmap="Blues")
    eje.set_xticks(ETIQUETAS, CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    eje.set_yticks(ETIQUETAS, CLASS_NAMES, fontsize=8)
    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")
    umbral = matriz.max() / 2
    for i in ETIQUETAS:
        for j in ETIQUETAS:
            if matriz[i, j]:
                eje.text(j, i, int(matriz[i, j]), ha="center", va="center", fontsize=8,
                         color="white" if matriz[i, j] > umbral else "black")
    eje.set_title(titulo)
    fig.colorbar(imagen, ax=eje, fraction=0.046)
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def figura_gradcam(modelo: nn.Module, metadatos: dict, split: str, destino: Path) -> None:
    """Una imagen por clase (la primera del split): original y Grad-CAM superpuesto."""
    datos = EuroSATDataset(split=split, image_size=None, augment=False)
    primera_por_clase: dict[int, Path] = {}
    for ruta, etiqueta in datos._samples:
        primera_por_clase.setdefault(etiqueta, ruta)
    modelo_cpu = modelo.to("cpu").eval()
    fig, ejes = plt.subplots(4, 5, figsize=(13, 10.5))
    for k, etiqueta in enumerate(ETIQUETAS):
        with Image.open(primera_por_clase[etiqueta]) as fuente:
            imagen = fuente.convert("RGB")
        x = preparar_imagen(imagen, metadatos)
        mapa, predicha = calcular_gradcam(modelo_cpu, x)
        fila, columna = 2 * (k // 5), k % 5
        ejes[fila, columna].imshow(imagen)
        ejes[fila, columna].set_title(CLASS_NAMES[etiqueta], fontsize=9)
        grande = imagen.resize(mapa.shape[::-1], Image.Resampling.BILINEAR)
        ejes[fila + 1, columna].imshow(grande)
        ejes[fila + 1, columna].imshow(mapa, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        acierto = "acierta" if predicha == etiqueta else "falla"
        ejes[fila + 1, columna].set_title(f"predice {CLASS_NAMES[predicha]} ({acierto})", fontsize=8)
    for eje in ejes.ravel():
        eje.axis("off")
    fig.suptitle(f"UD6 · Grad-CAM sobre la última etapa residual ({split})")
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=140)
    plt.close(fig)
    modelo.to(DEVICE)


def figura_gradcam_fallos(modelo: nn.Module, metadatos: dict, reporte: dict, destino: Path) -> None:
    """Grad-CAM de los errores con más confianza: hacia la clase predicha y hacia la real.

    Comparar los dos mapas muestra en qué se fijó el modelo para equivocarse y si la
    evidencia de la clase correcta estaba en otra zona de la imagen.
    """
    fallos = reporte["errores_con_mas_confianza"]
    modelo_cpu = modelo.to("cpu").eval()
    fig, ejes = plt.subplots(3, len(fallos), figsize=(3.1 * len(fallos), 9.6), squeeze=False)
    for k, fallo in enumerate(fallos):
        with Image.open(PROJECT_ROOT / fallo["ruta"]) as fuente:
            imagen = fuente.convert("RGB")
        x = preparar_imagen(imagen, metadatos)
        mapa_predicha, _ = calcular_gradcam(modelo_cpu, x, clase=CLASS_NAMES.index(fallo["predicha"]))
        mapa_real, _ = calcular_gradcam(modelo_cpu, x, clase=CLASS_NAMES.index(fallo["real"]))
        grande = imagen.resize(mapa_real.shape[::-1], Image.Resampling.BILINEAR)
        ejes[0, k].imshow(imagen)
        ejes[0, k].set_title(f"real: {fallo['real']}", fontsize=9)
        ejes[1, k].imshow(grande)
        ejes[1, k].imshow(mapa_predicha, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ejes[1, k].set_title(f"predice {fallo['predicha']}\n(confianza {fallo['confianza']:.2f})", fontsize=8)
        ejes[2, k].imshow(grande)
        ejes[2, k].imshow(mapa_real, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ejes[2, k].set_title(f"evidencia de {fallo['real']}", fontsize=8)
    for eje in ejes.ravel():
        eje.axis("off")
    fig.suptitle(f"UD6 · Grad-CAM de los errores con más confianza ({reporte['split']})")
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=140)
    plt.close(fig)
    modelo.to(DEVICE)


def flujo_fallos() -> None:
    """Hito 3: Grad-CAM sobre los fallos ya registrados en ud6_test.json. No vuelve a evaluar."""
    modelo, metadatos = cargar_modelo()
    reporte = json.loads((EXPERIMENTS_ROOT / "ud6_test.json").read_text(encoding="utf-8"))
    destino = FIGURES_ROOT / "ud6_gradcam_fallos_test.png"
    figura_gradcam_fallos(modelo, metadatos, reporte, destino)
    print(f"Grad-CAM de {len(reporte['errores_con_mas_confianza'])} fallos de prueba en {destino.relative_to(PROJECT_ROOT)}")


def reporte_por_clase(resultado: dict, split: str, n_fallos: int = 5) -> dict:
    """F1 por clase, matriz de confusión y los errores con más confianza."""
    y_real, y_pred, confianza = resultado["y_real"], resultado["y_pred"], resultado["confianza"]
    f1_clase = f1_score(y_real, y_pred, average=None, labels=ETIQUETAS, zero_division=0)
    matriz = confusion_matrix(y_real, y_pred, labels=ETIQUETAS)
    rutas = [r["ruta"] for r in EuroSATDataset(split=split, image_size=None)._rows]
    errores = np.flatnonzero(y_real != y_pred)
    peores = errores[np.argsort(-confianza[errores])][:n_fallos]
    return {
        "split": split,
        "muestras": int(len(y_real)),
        "loss": resultado["loss"],
        "accuracy": resultado["acc"],
        "f1_macro": resultado["f1_macro"],
        "f1_por_clase": {c: round(float(v), 4) for c, v in zip(CLASS_NAMES, f1_clase)},
        "matriz_confusion": matriz.tolist(),
        "errores": int(len(errores)),
        "errores_con_mas_confianza": [
            {
                "ruta": rutas[i],
                "real": CLASS_NAMES[y_real[i]],
                "predicha": CLASS_NAMES[y_pred[i]],
                "confianza": round(float(confianza[i]), 4),
            }
            for i in peores
        ],
    }


def escribir_json(datos: dict, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Flujos
# ---------------------------------------------------------------------------
def flujo_entrenamiento(args: argparse.Namespace) -> None:
    config = {
        "seed": SEED,
        "tamano_entrada": IMG_SIZE_CNN,
        "anchos": list(ANCHOS),
        "dropout_p": DROPOUT_P,
        "batch_size": args.batch_size,
        "epocas": args.epocas,
        "optimizador": "AdamW",
        "lr_max": args.lr,
        "scheduler": "OneCycleLR",
        "weight_decay": args.weight_decay,
        "amp_fp16": DEVICE.type == "cuda",
        "num_workers": args.num_workers,
        "max_lotes": None,
        "gpu": GPU,
        "torch": torch.__version__,
    }
    if args.smoke:
        config.update(epocas=1, batch_size=8, max_lotes=3)
    print(json.dumps(config, indent=2, ensure_ascii=False))

    media, desv = estadisticas_de_entrenamiento()
    config["media_train"], config["desv_train"] = list(media), list(desv)
    print("Normalización (solo train):", media, desv)
    loaders = build_eurosat_dataloaders(
        batch_size=config["batch_size"],
        image_size=IMG_SIZE_CNN,
        augment_train=True,
        normalization=(media, desv),
        num_workers=config["num_workers"],
        seed=SEED,
    )
    for split, loader in loaders.items():
        print(f"{split:>5}: {len(loader.dataset):>5} imágenes, {len(loader):>3} lotes")

    modelo, historial, mejor = entrenar(config, loaders)
    metadatos = {
        "modelo": NOMBRE_MODELO,
        "arquitectura": "CNNResidual",
        "anchos": list(ANCHOS),
        "dropout_p": DROPOUT_P,
        "tamano_entrada": IMG_SIZE_CNN,
        "media": list(media),
        "desv": list(desv),
        "clases": list(CLASS_NAMES),
        "mejor_epoca": mejor["epoca"],
        "f1_macro_val": round(mejor["f1"], 4),
    }
    if args.smoke:
        print("Prueba rápida terminada: no se guarda nada.")
        return

    guardar_modelo(modelo, metadatos)
    escribir_json(historial, EXPERIMENTS_ROOT / f"{NOMBRE_MODELO}.json")
    figura_curvas(historial, FIGURES_ROOT / "ud6_curvas_h2.png")

    # Reporte en validación con la mejor época ya cargada
    val = predecir(modelo, loaders["val"], config["amp_fp16"])
    reporte = reporte_por_clase(val, "val")
    escribir_json(reporte, EXPERIMENTS_ROOT / "ud6_val.json")
    figura_confusion(np.array(reporte["matriz_confusion"]), "UD6 · Matriz de confusión en validación",
                     FIGURES_ROOT / "ud6_confusion_val.png")
    figura_gradcam(modelo, metadatos, "val", FIGURES_ROOT / "ud6_gradcam_val.png")

    i = historial["mejor_epoca"] - 1
    fila = {
        "Modelo": "CNN residual desde cero",
        "Mejor_epoca": historial["mejor_epoca"],
        "Acc_val": round(historial["acc_val"][i], 4),
        "F1_macro_val": round(historial["metrica_val"][i], 4),
        "Params_Entrenables": historial["parametros_entrenables"],
        "Pct_Params_Entrenables": 100.0,
        "Tiempo_por_epoca_s": round(float(np.mean(historial["tiempo_s"])), 2),
        "Tiempo_total_s": round(float(np.sum(historial["tiempo_s"])), 1),
        "GPU": GPU,
    }
    with (EXPERIMENTS_ROOT / "ud6_tabla_h2_validacion.csv").open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(fila))
        escritor.writeheader()
        escritor.writerow(fila)
    print("\nTabla inicial en validación:")
    for clave, valor in fila.items():
        print(f"  {clave:<24} {valor}")
    print(f"\nListo. Pesos en models/{NOMBRE_MODELO}.pt; figuras en experiments/figures/.")


def flujo_prueba() -> None:
    """Hito 3: una sola evaluación en la prueba sellada, con el checkpoint ya entrenado."""
    modelo, metadatos = cargar_modelo()
    modelo.to(DEVICE)
    historial = json.loads((EXPERIMENTS_ROOT / f"{NOMBRE_MODELO}.json").read_text(encoding="utf-8"))
    loaders = build_eurosat_dataloaders(
        batch_size=historial["config"]["batch_size"],
        image_size=metadatos["tamano_entrada"],
        augment_train=False,
        normalization=(tuple(metadatos["media"]), tuple(metadatos["desv"])),
        num_workers=0,
        seed=SEED,
    )
    prueba = predecir(modelo, loaders["test"], usar_amp=False)
    reporte = reporte_por_clase(prueba, "test")
    escribir_json(reporte, EXPERIMENTS_ROOT / "ud6_test.json")
    figura_confusion(np.array(reporte["matriz_confusion"]), "UD6 · Matriz de confusión en prueba",
                     FIGURES_ROOT / "ud6_confusion_test.png")
    figura_gradcam(modelo, metadatos, "test", FIGURES_ROOT / "ud6_gradcam_test.png")

    tiempo_total = round(float(np.sum(historial["tiempo_s"])), 1)
    filas = [
        dict(zip(ABLATION_COLUMNS, ("UD6", "CNN residual desde cero", historial["parametros_entrenables"],
                                    100.0, tiempo_total, nombre, round(valor, 4))))
        for nombre, valor in (("Accuracy", reporte["accuracy"]), ("F1_macro", reporte["f1_macro"]))
    ]
    with (EXPERIMENTS_ROOT / "ud6_ablation.csv").open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=ABLATION_COLUMNS)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"Prueba: accuracy {reporte['accuracy']:.4f} | F1 macro {reporte['f1_macro']:.4f} | "
          f"{reporte['errores']} errores de {reporte['muestras']}")
    print("Filas para la tabla consolidada en experiments/ud6_ablation.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="UD6: CNN residual desde cero (Parte 1).")
    parser.add_argument("--epocas", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3, help="tasa de aprendizaje máxima de OneCycleLR")
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="prueba rápida sin guardar nada")
    parser.add_argument("--evaluar-test", action="store_true", help="Hito 3: evalúa una vez en prueba")
    parser.add_argument("--fallos", action="store_true", help="Hito 3: Grad-CAM de los fallos de prueba")
    args = parser.parse_args()
    print(f"Dispositivo: {DEVICE} ({GPU}) · raíz: {PROJECT_ROOT}")
    if args.fallos:
        flujo_fallos()
    elif args.evaluar_test:
        flujo_prueba()
    else:
        flujo_entrenamiento(args)


if __name__ == "__main__":
    main()

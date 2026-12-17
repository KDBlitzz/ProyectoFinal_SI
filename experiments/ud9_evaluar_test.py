"""UD9 · Hito 3: RNN, Bi-LSTM y GRU evaluadas en la prueba cronológica (Parte 4).

Uso (desde la raíz):  python experiments/ud9_evaluar_test.py --confirmar

En el Hito 2 solo se guardaron los pesos de la GRU, el modelo elegido en validación. Para medir
también RNN y Bi-LSTM en prueba, este script reconstruye los tres modelos con la misma semilla,
los mismos datos y la misma configuración, y comprueba que son los mismos de la comparación en
validación antes de tocar la prueba:

  * el historial de las 60 épocas (pérdidas y F1 de validación) debe coincidir con
    experiments/sequences/secuencial_{rnn,bilstm,gru}.json;
  * la mejor época y el umbral elegido en validación deben ser los guardados;
  * los pesos de la GRU deben coincidir con models/mejor_secuencial.pt;
  * el escalado debe ser el guardado en models/mejor_secuencial.json.

Si algo no coincide, el script se detiene sin evaluar ni escribir nada. No vuelve a elegir
umbrales ni modelo: cada red usa el umbral que quedó fijado en validación y la GRU sigue siendo
la seleccionada. No modifica models/ ni la serie de prueba de la GRU.

Salidas:
    experiments/sequences/secuencial_{rnn,bilstm}_test.json   métricas de prueba
    experiments/sequences/tabla_ablacion_secuencial.csv       columnas de prueba de los tres
    experiments/sequences/ud9_test_probabilidades.csv         probabilidad de cada modelo por día
    experiments/sequences/ud9_reproduccion.json               comprobaciones de la reconstrucción
    experiments/figures/ud9_test_confusion.png                matrices de confusión de los tres
    experiments/figures/ud9_test_fallos.png                   probabilidades de la GRU por región
    experiments/figures/ud9_auditoria.png                     auditoría de sesgo geográfico
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from backend.config import EXPERIMENTS_ROOT, FIGURES_ROOT, MODELS_ROOT
from backend.services.secuencias import (
    TIPOS_MODELO,
    entrenar_modelo_secuencial,
    evaluar_particion,
)
from data.datos_clima import (
    FEATURES_CLIMA,
    EscaladorClima,
    asignar_particion_cronologica,
    construir_dataset_unificado,
    construir_ventanas,
)

SEQ = EXPERIMENTS_ROOT / "sequences"
NOMBRES = {"rnn": "RNN", "bilstm": "Bi-LSTM", "gru": "GRU"}
REGIONES = {"Bejaia": "Bejaia", "Sidi_Bel_Abbes": "Sidi-Bel-Abbes", "Ambas": "Ambas"}
TOLERANCIA = 1e-6


def preparar_ventanas() -> tuple[dict, EscaladorClima, pd.DataFrame]:
    """Reconstruye las ventanas del Hito 2 desde la caché local, sin escribir archivos."""
    completo = construir_dataset_unificado(usar_cache=True)
    completo = asignar_particion_cronologica(
        completo, fecha_val_inicio="2012-08-26", fecha_test_inicio="2012-09-13"
    )
    ventanas = construir_ventanas(completo)
    escalador = EscaladorClima(FEATURES_CLIMA)
    ventanas["train"]["X_scaled"] = escalador.fit_transform(ventanas["train"]["X"])
    for split in ("val", "test"):
        ventanas[split]["X_scaled"] = escalador.transform(ventanas[split]["X"])
    return ventanas, escalador, completo


def comprobar(nombre: str, ok: bool, detalle: str, registro: list[dict]) -> None:
    registro.append({"comprobacion": nombre, "ok": bool(ok), "detalle": detalle})
    print(f"[{'OK' if ok else 'FALLA'}] {nombre}: {detalle}")


def reconstruir(ventanas: dict, escalador: EscaladorClima) -> tuple[dict, list[dict]]:
    registro: list[dict] = []
    metadata = json.loads((MODELS_ROOT / "mejor_secuencial.json").read_text(encoding="utf-8"))
    for clave, nuestro in (("mean", escalador.mean_), ("std", escalador.std_)):
        dif = float(np.max(np.abs(np.asarray(metadata["escalado"][clave]) - nuestro)))
        comprobar(f"escalado {clave}", dif <= TOLERANCIA, f"diferencia máxima {dif:.2e}", registro)

    train, val = ventanas["train"], ventanas["val"]
    modelos = {}
    for tipo in TIPOS_MODELO:
        guardado = json.loads((SEQ / f"secuencial_{tipo}.json").read_text(encoding="utf-8"))
        cfg = guardado["config"]
        modelo, historial = entrenar_modelo_secuencial(
            tipo, train["X_scaled"], train["y"], val["X_scaled"], val["y"],
            hidden=cfg["hidden"], capas=cfg["capas"], dropout=cfg["dropout"],
            epocas=cfg["epocas"], batch_size=cfg["batch_size"], lr=cfg["lr"],
            weight_decay=cfg["weight_decay"], seed=cfg["seed"],
            device=torch.device("cpu"),
        )
        dif = max(
            float(np.max(np.abs(np.asarray(historial[k]) - np.asarray(guardado[k]))))
            for k in ("loss_train", "loss_val", "metrica_val")
        )
        comprobar(f"{NOMBRES[tipo]}: historial de 60 épocas", dif <= TOLERANCIA,
                  f"diferencia máxima {dif:.2e}", registro)
        for clave in ("mejor_epoca", "umbral_optimo_val", "f1_val_optimo", "auc_val"):
            a, b = historial["config"][clave], cfg[clave]
            comprobar(f"{NOMBRES[tipo]}: {clave}", abs(float(a) - float(b)) <= TOLERANCIA,
                      f"reconstruido {a}, guardado {b}", registro)
        modelos[tipo] = {"modelo": modelo, "umbral": float(cfg["umbral_optimo_val"]), "config": cfg}

    pesos = torch.load(MODELS_ROOT / "mejor_secuencial.pt", map_location="cpu")
    estado = modelos["gru"]["modelo"].state_dict()
    dif = max(float((estado[k].cpu() - pesos[k]).abs().max()) for k in pesos)
    comprobar("GRU: pesos iguales a models/mejor_secuencial.pt", dif <= TOLERANCIA,
              f"diferencia máxima {dif:.2e}", registro)
    return modelos, registro


def figura_confusion(resultados: dict, destino: Path) -> None:
    fig, ejes = plt.subplots(1, 3, figsize=(12, 3.9))
    for eje, (tipo, res) in zip(ejes, resultados.items()):
        m = res["metricas"]["matriz_confusion"]
        matriz = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        eje.imshow(matriz, cmap="Blues", vmin=0, vmax=matriz.sum())
        for i in range(2):
            for j in range(2):
                eje.text(j, i, matriz[i, j], ha="center", va="center", fontsize=14,
                         color="white" if matriz[i, j] > matriz.sum() / 2 else "black")
        eje.set_xticks([0, 1], ["sin incendio", "con incendio"])
        eje.set_yticks([0, 1], ["sin incendio", "con incendio"])
        eje.set_xlabel("Predicho")
        if tipo == "rnn":
            eje.set_ylabel("Real")
        sel = " (seleccionada)" if tipo == "gru" else ""
        eje.set_title(f"{NOMBRES[tipo]}{sel}\nF1 {res['metricas']['f1']:.3f} · AUC {res['metricas']['auc']:.3f}"
                      f" · umbral {res['metricas']['umbral']:.2f}", fontsize=10)
    fig.suptitle("UD9 · Matrices de confusión en prueba (36 ventanas, 13-30 sep 2012, 17 con incendio)")
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def figura_fallos(destino: Path) -> None:
    serie = pd.read_csv(SEQ / "serie_prueba.csv", parse_dates=["fecha"])
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for eje, (region, g) in zip(ejes, serie.groupby("region")):
        g = g.sort_values("fecha")
        eje.plot(g["fecha"], g["prob_riesgo"], color="#2b6cb0", lw=1.4, label="Probabilidad de la GRU")
        con, sin = g[g["etiqueta"] == 1], g[g["etiqueta"] == 0]
        eje.scatter(con["fecha"], con["prob_riesgo"], color="#c62828", s=26, zorder=3, label="Día con incendio")
        eje.scatter(sin["fecha"], sin["prob_riesgo"], facecolor="white", edgecolor="#2b6cb0", s=22,
                    zorder=3, label="Día sin incendio")
        eje.axhline(float(g["umbral_usado"].iloc[0]), color="black", ls="--", lw=1, label="Umbral 0.48")
        eje.set_title(REGIONES.get(region, region))
        eje.set_ylim(0, 1)
        eje.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        eje.tick_params(axis="x", rotation=30, labelsize=8)
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel("Probabilidad de incendio")
    ejes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("UD9 · Fallos de la GRU en prueba: punto rojo bajo la línea = incendio no detectado; "
                 "punto blanco sobre la línea = falsa alarma")
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def figura_auditoria(destino: Path) -> None:
    a = pd.read_csv(SEQ / "auditoria_sesgo_geografico.csv")
    etiquetas = [f"{REGIONES[e]} → {REGIONES[p]}" for e, p in zip(a["entrenamiento"], a["prueba"])]
    x = np.arange(len(a))
    fig, eje = plt.subplots(figsize=(10, 4.2))
    b1 = eje.bar(x - 0.19, a["f1_test"], 0.38, label="F1", color="#2b6cb0")
    b2 = eje.bar(x + 0.19, a["auc_test"], 0.38, label="AUC", color="#9cb8d9")
    eje.bar_label(b1, fmt="%.2f", fontsize=8)
    eje.bar_label(b2, fmt="%.2f", fontsize=8)
    eje.axhline(0.5, color="gray", ls=":", lw=1)
    eje.text(-0.45, 0.52, "AUC 0.5 = azar", fontsize=8, color="gray")
    eje.set_xticks(x, etiquetas, rotation=20, ha="right", fontsize=9)
    eje.set_ylim(0, 1)
    eje.set_ylabel("Valor en prueba")
    eje.legend(loc="upper right", ncol=2, fontsize=9)
    eje.grid(axis="y", alpha=0.3)
    fig.suptitle("UD9 · Auditoría de sesgo geográfico (entrenamiento → prueba, 18 ventanas por región)")
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--confirmar", action="store_true",
                        help="necesario para evaluar en la partición de prueba")
    args = parser.parse_args()
    if not args.confirmar:
        parser.error("la prueba se toca una sola vez: vuelve a ejecutar con --confirmar")

    ventanas, escalador, _ = preparar_ventanas()
    modelos, registro = reconstruir(ventanas, escalador)
    if not all(r["ok"] for r in registro):
        sys.exit("La reconstrucción no coincide con el Hito 2: no se evalúa la prueba.")

    test = ventanas["test"]
    resultados = {}
    for tipo, info in modelos.items():
        metricas, probs = evaluar_particion(info["modelo"], test["X_scaled"], test["y"],
                                            umbral=info["umbral"], device=torch.device("cpu"))
        resultados[tipo] = {"metricas": metricas, "probs": probs}

    guardado_gru = json.loads((SEQ / "secuencial_gru_test.json").read_text(encoding="utf-8"))
    dif = max(abs(float(resultados["gru"]["metricas"][k]) - float(guardado_gru[k]))
              for k in ("f1", "auc", "precision", "recall", "accuracy"))
    comprobar("GRU: métricas de prueba iguales a las del Hito 2", dif <= TOLERANCIA,
              f"diferencia máxima {dif:.2e}", registro)
    if dif > TOLERANCIA:
        sys.exit("Las métricas de la GRU no coinciden con las del Hito 2: no se escribe nada.")

    for tipo in ("rnn", "bilstm"):
        (SEQ / f"secuencial_{tipo}_test.json").write_text(
            json.dumps(resultados[tipo]["metricas"], indent=2, ensure_ascii=False), encoding="utf-8")

    tabla = pd.read_csv(SEQ / "tabla_ablacion_secuencial.csv")
    for i, fila in tabla.iterrows():
        m = resultados[fila["modelo"].lower()]["metricas"]
        for col, clave in (("f1_test", "f1"), ("auc_test", "auc"),
                           ("precision_test", "precision"), ("recall_test", "recall")):
            tabla.loc[i, col] = m[clave]
    tabla.to_csv(SEQ / "tabla_ablacion_secuencial.csv", index=False)

    fechas = pd.to_datetime(test["fechas"]).strftime("%Y-%m-%d")
    probas = pd.DataFrame({"fecha": fechas, "region": test["regiones"], "etiqueta": test["y"]})
    for tipo in TIPOS_MODELO:
        probas[f"prob_{tipo}"] = np.round(resultados[tipo]["probs"], 4)
        probas[f"pred_{tipo}"] = (resultados[tipo]["probs"] >= modelos[tipo]["umbral"]).astype(int)
    probas.sort_values(["region", "fecha"]).to_csv(SEQ / "ud9_test_probabilidades.csv", index=False)

    (SEQ / "ud9_reproduccion.json").write_text(json.dumps({
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "descripcion": "Reconstrucción de los modelos del Hito 2 antes de evaluar RNN y Bi-LSTM en prueba.",
        "tolerancia": TOLERANCIA,
        "comprobaciones": registro,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    figura_confusion(resultados, FIGURES_ROOT / "ud9_test_confusion.png")
    figura_fallos(FIGURES_ROOT / "ud9_test_fallos.png")
    figura_auditoria(FIGURES_ROOT / "ud9_auditoria.png")

    print()
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()

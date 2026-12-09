"""UD7 · Hito 1: auditoría del ViT-B/16 de timm antes de entrenar (Parte 2).

Comprueba que el backbone carga, que las capas MLP están donde se espera, cuenta
los parámetros entrenables de cada variante de la ablación (Full Fine-Tuning y
LoRA r = 4, 8, 16), verifica la identidad de LoRA en t = 0 y la fusión de pesos,
y pasa un lote real de EuroSAT por el modelo con los loaders compartidos.

Uso, desde la raíz del repositorio:
    python experiments/ud7_h1_auditoria.py              # descarga los pesos de timm
    python experiments/ud7_h1_auditoria.py --sin-pesos  # sin internet: pesos aleatorios

Salidas:
    experiments/ud7_parametros_h1.csv   tabla de parámetros por variante
    experiments/ud7_h1_auditoria.json   resultado de cada comprobación
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import EXPERIMENTS_ROOT, NUM_CLASSES, fix_seed  # noqa: E402
from backend.services.ud7_transfer_lora import (  # noqa: E402
    NOMBRE_BACKBONE,
    RANGOS_LORA,
    LoRALinear,
    construir_vit,
    contar_parametros,
    fusionar_lora,
    grupos_discriminativos,
    inyectar_lora,
    normalizacion_backbone,
    preparar_fase1,
    preparar_fase2,
    run_ud7_transfer,
    tamano_entrada,
)
from data.datasets import build_eurosat_dataloaders  # noqa: E402

D_MODELO, D_MLP, CABEZA = 768, 3072, 768 * NUM_CLASSES + NUM_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sin-pesos", action="store_true", help="No descargar los pesos preentrenados.")
    args = parser.parse_args()
    preentrenado = not args.sin_pesos

    fix_seed()
    resultado: dict = {"backbone": NOMBRE_BACKBONE, "pesos_preentrenados": preentrenado, "comprobaciones": {}}
    chequeos = resultado["comprobaciones"]

    # 1. Carga del backbone y configuración de entrada
    t0 = time.perf_counter()
    base = construir_vit(preentrenado=preentrenado)
    resultado["segundos_carga"] = round(time.perf_counter() - t0, 1)
    media, desv = normalizacion_backbone(base)
    lado = tamano_entrada(base)
    resultado["entrada"] = {"lado": lado, "media": media, "desv": desv}
    print(f"Backbone: {NOMBRE_BACKBONE} (preentrenado={preentrenado}, {resultado['segundos_carga']} s)")
    print(f"Entrada: {lado}x{lado}, media={media}, desv={desv}")

    # 2. Nombres de capa: 12 bloques con mlp.fc1 (768->3072) y mlp.fc2 (3072->768)
    capas_ok = len(base.blocks) == 12 and all(
        (b.mlp.fc1.in_features, b.mlp.fc1.out_features, b.mlp.fc2.in_features, b.mlp.fc2.out_features)
        == (D_MODELO, D_MLP, D_MLP, D_MODELO)
        for b in base.blocks
    )
    chequeos["capas_mlp_fc1_fc2"] = capas_ok
    print(f"[{'OK' if capas_ok else 'FALLO'}] 12 bloques con mlp.fc1 768->3072 y mlp.fc2 3072->768")

    # 3. Tabla de parámetros por variante
    filas = []
    fase1 = preparar_fase1(construir_vit(preentrenado=False))
    filas.append({"variante": "Full FT · fase 1 (solo cabeza)", **contar_parametros(fase1)})
    fase2 = preparar_fase2(construir_vit(preentrenado=False))
    filas.append({"variante": "Full FT · fase 2 (todo el ViT)", **contar_parametros(fase2)})

    cobertura_ok = True
    grupos = grupos_discriminativos(fase2, lr_base=8e-4)
    n_en_grupos = sum(p.numel() for g in grupos for p in g["params"])
    ids = [id(p) for g in grupos for p in g["params"]]
    cobertura_ok = n_en_grupos == filas[-1]["parametros_entrenables"] and len(ids) == len(set(ids))
    resultado["grupos_fase2"] = [
        {"grupo": g["name"], "lr": g["lr"], "parametros": sum(p.numel() for p in g["params"])} for g in grupos
    ]
    chequeos["grupos_cubren_todo_una_vez"] = cobertura_ok

    formula_ok = True
    for r in RANGOS_LORA:
        modelo_r = inyectar_lora(construir_vit(preentrenado=False), r=r)
        conteo = contar_parametros(modelo_r)
        esperado = 12 * 2 * r * (D_MODELO + D_MLP) + CABEZA
        formula_ok &= conteo["parametros_entrenables"] == esperado
        filas.append({"variante": f"LoRA r = {r} (alpha = {2 * r})", **conteo})
    chequeos["lora_coincide_con_formula"] = formula_ok

    ruta_csv = EXPERIMENTS_ROOT / "ud7_parametros_h1.csv"
    with ruta_csv.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    resultado["tabla_parametros"] = filas

    print("\nVariante                          Totales      Entrenables   % entrenables")
    for fila in filas:
        print(
            f"{fila['variante']:<32} {fila['parametros_totales']:>11,} {fila['parametros_entrenables']:>13,}"
            f" {fila['pct_entrenables']:>12.4f}"
        )
    print(f"[{'OK' if formula_ok else 'FALLO'}] LoRA: 12·2·r·(768+3072) + cabeza ({CABEZA:,})")
    print(f"[{'OK' if cobertura_ok else 'FALLO'}] Grupos de la fase 2 cubren cada parámetro una sola vez")
    for g in resultado["grupos_fase2"]:
        print(f"    {g['grupo']:<28} lr={g['lr']:.2e}  {g['parametros']:>11,} parámetros")

    # 4. Identidad de LoRA en t = 0 y fusión de pesos (sobre el backbone cargado)
    x = torch.randn(2, 3, lado, lado)
    base.eval()
    with torch.no_grad():
        salida_base = base(x)
    con_lora = inyectar_lora(base, r=8, dropout_p=0.0).eval()
    with torch.no_grad():
        dif_t0 = (con_lora(x) - salida_base).abs().max().item()
        for modulo in con_lora.modules():
            if isinstance(modulo, LoRALinear):
                modulo.lora_B.normal_(0.0, 0.02)  # simula adaptadores ya entrenados
        salida_lora = con_lora(x)
        dif_fusion = (fusionar_lora(con_lora)(x) - salida_lora).abs().max().item()
    chequeos["identidad_t0"] = dif_t0 < 1e-5
    chequeos["fusion_equivalente"] = dif_fusion < 1e-3
    resultado["dif_max_t0"] = dif_t0
    resultado["dif_max_fusion"] = dif_fusion
    print(f"[{'OK' if chequeos['identidad_t0'] else 'FALLO'}] Identidad en t = 0: diferencia máxima {dif_t0:.2e}")
    print(f"[{'OK' if chequeos['fusion_equivalente'] else 'FALLO'}] Fusión de pesos: diferencia máxima {dif_fusion:.2e}")

    # 5. Un lote real de EuroSAT con los loaders compartidos (Parte 1)
    loaders = build_eurosat_dataloaders(image_size=lado, normalization=(media, desv), batch_size=8)
    resultado["imagenes_por_split"] = {s: len(l.dataset) for s, l in loaders.items()}
    imagenes, etiquetas = next(iter(loaders["val"]))
    base_eval = construir_vit(preentrenado=preentrenado).eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = base_eval(imagenes)
    resultado["segundos_lote_8_cpu"] = round(time.perf_counter() - t0, 2)
    lote_ok = tuple(imagenes.shape) == (8, 3, lado, lado) and tuple(logits.shape) == (8, NUM_CLASSES)
    chequeos["lote_eurosat_pasa_por_el_vit"] = lote_ok
    print(
        f"[{'OK' if lote_ok else 'FALLO'}] Lote EuroSAT {tuple(imagenes.shape)} -> logits {tuple(logits.shape)}"
        f" ({resultado['segundos_lote_8_cpu']} s en {torch.device('cpu')}); splits {resultado['imagenes_por_split']}"
    )

    # 6. El servicio responde aunque todavía no haya modelo entrenado
    dto = run_ud7_transfer(imagenes[0], use_lora=True)
    chequeos["servicio_responde_dto"] = dto["unidad"] == "UD7" and dto["estado"] == "sin_checkpoint"
    resultado["dto_sin_entrenar"] = dto
    print(f"[{'OK' if chequeos['servicio_responde_dto'] else 'FALLO'}] Servicio: {json.dumps(dto, ensure_ascii=False)}")

    ruta_json = EXPERIMENTS_ROOT / "ud7_h1_auditoria.json"
    ruta_json.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    fallos = [k for k, v in chequeos.items() if not v]
    print(f"\n{len(chequeos) - len(fallos)}/{len(chequeos)} comprobaciones OK. Salidas: {ruta_csv.name}, {ruta_json.name}")
    if fallos:
        raise SystemExit(f"Fallaron: {fallos}")


if __name__ == "__main__":
    main()

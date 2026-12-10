"""Orquestador de la capa 2: RNAPBackendService y fusion tardia (Parte 5).

Es el unico punto de entrada para el tablero: llama a los cuatro servicios, calcula el
indice combinado y devuelve DTO/JSON (diccionarios con una llave por unidad y
``fusion_tardia``). No importa streamlit ni gradio.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from backend.ablation import read_ablation
from backend.adaptadores import UD7Adapter, cargar_ud8
from backend.config import CLASS_NAMES, MANIFEST_PATH, PROJECT_ROOT, SEED
from backend.services.ud6_cnn import UD6Service
from backend.services.ud9_sequences import UD9Service

# --- Fusion tardia ---------------------------------------------------------------------
PESO_VISUAL = 0.55
PESO_SECUENCIAL = 0.45
UMBRAL_ALERTA = 0.75
UMBRAL_AMARILLO = 0.50  # propuesta inicial; se ajusta en validacion, nunca en prueba

# Vulnerabilidad al fuego segun la clase que predice el mejor modelo de vision:
# alta para bosque, pasto y vegetacion; nula para agua (propuesta del equipo, seccion 3.6).
VULNERABILIDAD_POR_CLASE = {
    "Forest": 1.0,
    "HerbaceousVegetation": 0.9,
    "Pasture": 0.8,
    "PermanentCrop": 0.6,
    "AnnualCrop": 0.5,
    "Residential": 0.3,
    "Industrial": 0.2,
    "Highway": 0.1,
    "River": 0.0,
    "SeaLake": 0.0,
}
assert set(VULNERABILIDAD_POR_CLASE) == set(CLASS_NAMES)

LIMITACIONES = (
    "Las imagenes son de Europa (EuroSAT) y el clima es de Argelia. El indice demuestra la "
    "fusion de dos fuentes; no describe un lugar real.",
    "No existe una etiqueta conjunta imagen-clima: los escenarios emparejados reportan la "
    "distribucion del indice, no una exactitud de la fusion.",
    "EuroSAT no tiene una clase de area quemada; la vulnerabilidad se infiere del uso de suelo.",
)


def vulnerabilidad(clase: str) -> float:
    if clase not in VULNERABILIDAD_POR_CLASE:
        raise ValueError(f"Clase desconocida: {clase}")
    return VULNERABILIDAD_POR_CLASE[clase]


def indice_combinado(
    vuln: float, riesgo_climatico: float, peso_visual: float = PESO_VISUAL, peso_secuencial: float = PESO_SECUENCIAL
) -> float:
    """score = w_visual * vulnerabilidad + w_seq * riesgo_climatico, en [0, 1]."""
    if min(peso_visual, peso_secuencial) < 0 or abs(peso_visual + peso_secuencial - 1.0) > 1e-6:
        raise ValueError("Los pesos deben ser >= 0 y sumar 1.")
    for valor in (vuln, riesgo_climatico):
        if not 0.0 <= valor <= 1.0:
            raise ValueError("vulnerabilidad y riesgo climatico deben estar en [0, 1].")
    return peso_visual * vuln + peso_secuencial * riesgo_climatico


def semaforo(score: float, umbral_alerta: float = UMBRAL_ALERTA, umbral_amarillo: float = UMBRAL_AMARILLO) -> str:
    if not 0.0 <= umbral_amarillo <= umbral_alerta <= 1.0:
        raise ValueError("Se requiere 0 <= umbral_amarillo <= umbral_alerta <= 1.")
    if score >= umbral_alerta:
        return "rojo"
    return "amarillo" if score >= umbral_amarillo else "verde"


def emparejar_escenarios(n_imagenes: int, n_ventanas: int, seed: int = SEED) -> list[int]:
    """Regla fija con semilla: baraja los indices de ventana y los recorre en ciclo.

    Cada ventana se usa una vez antes de repetirse; la misma semilla da siempre los mismos
    pares. Devuelve, para cada imagen, el indice de su ventana climatica.
    """
    if n_imagenes < 0 or n_ventanas <= 0:
        raise ValueError("n_imagenes debe ser >= 0 y n_ventanas > 0.")
    rng = random.Random(seed)
    asignadas: list[int] = []
    while len(asignadas) < n_imagenes:
        orden = list(range(n_ventanas))
        rng.shuffle(orden)
        asignadas.extend(orden)
    return asignadas[:n_imagenes]


class RNAPBackendService:
    """Orquestador: unico que carga/llama a los servicios y devuelve DTO."""

    def __init__(self, project_root: Path | str = PROJECT_ROOT) -> None:
        self.project_root = Path(project_root)
        self.ud6 = UD6Service()
        self.ud7 = UD7Adapter()
        self.ud8 = cargar_ud8()
        self.ud9 = UD9Service()
        self._servicios = {s.nombre: s for s in (self.ud6, self.ud7, self.ud8, self.ud9)}

    # --- estado y datos ----------------------------------------------------------------
    def estado(self) -> dict:
        modos = {nombre: s.modo for nombre, s in self._servicios.items()}
        return {
            "modos": modos,
            "stubs": sorted(n for n, m in modos.items() if m != "real"),
            "todo_real": all(m == "real" for m in modos.values()),
        }

    def listar_imagenes(self, split: str = "test") -> list[dict]:
        """Filas de imagen del manifest para un split: {ruta, clase}."""
        if split not in {"train", "val", "test"}:
            raise ValueError("split debe ser train, val o test.")
        if not MANIFEST_PATH.is_file():
            raise FileNotFoundError(f"No existe {MANIFEST_PATH}; corre data/get_data.py.")
        with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as source:
            return [
                {"ruta": row["ruta"], "clase": row["ground_truth"]}
                for row in csv.DictReader(source)
                if row["modalidad"] == "imagen" and row["split"] == split
            ]

    def cargar_imagen(self, ruta: str) -> Image.Image:
        destino = (self.project_root / ruta).resolve()
        if not destino.is_relative_to(self.project_root.resolve()):
            raise ValueError("La ruta sale del proyecto.")
        with Image.open(destino) as source:
            return source.convert("RGB")

    def ventanas_climaticas(self) -> dict:
        return self.ud9.ventanas_prueba()

    # --- consultas por pestana ---------------------------------------------------------
    def clasificar(self, image: Image.Image) -> dict:
        """Pestana 1: clase con la CNN y con el mejor modelo de transfer, mas Grad-CAM."""
        return {
            "ud6_cnn": {"modo": self.ud6.modo, **self.ud6.predict(image)},
            "ud7_transfer_lora": {"modo": self.ud7.modo, **self.ud7.predict(image)},
        }

    def gradcam_superpuesto(self, image: Image.Image, alpha: float = 0.45) -> Image.Image:
        base = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        calor = np.clip(self.ud6.gradcam(image), 0, 1)
        mapa = np.stack([calor, 1 - np.abs(2 * calor - 1), 1 - calor], axis=-1)  # azul->verde->rojo
        mezcla = (1 - alpha) * base + alpha * mapa
        return Image.fromarray((np.clip(mezcla, 0, 1) * 255).astype(np.uint8))

    def reconstruir(self, image: Image.Image, nivel_ruido: float, nivel_nubes: float, seed: int = SEED) -> dict:
        """Pestana 2: parche corrupto, reconstruccion DAE/VAE y metricas contra el parche limpio."""
        return {"modo": self.ud8.modo, **self.ud8.reconstruir(image, nivel_ruido, nivel_nubes, seed)}

    def espacio_latente(self) -> dict | None:
        """t-SNE 2D de UD8 ({x, y, clase}) o None si aun no esta disponible."""
        return self.ud8.espacio_latente()

    def pronosticar(self, indice_ventana: int) -> dict:
        ventanas = self.ud9.ventanas_prueba()
        if not 0 <= indice_ventana < len(ventanas["X"]):
            raise IndexError("indice_ventana fuera de rango.")
        return {"modo": self.ud9.modo, **self.ud9.predict(ventanas["X"][indice_ventana])}

    def fusionar(
        self,
        image: Image.Image,
        indice_ventana: int,
        peso_visual: float = PESO_VISUAL,
        umbral_alerta: float = UMBRAL_ALERTA,
        umbral_amarillo: float = UMBRAL_AMARILLO,
    ) -> dict:
        """Pestana 3: indice combinado de una imagen con una ventana climatica."""
        visual = self.ud7.predict(image)
        secuencial = self.pronosticar(indice_ventana)
        vuln = vulnerabilidad(visual["clase"])
        score = indice_combinado(vuln, secuencial["probabilidad"], peso_visual, 1.0 - peso_visual)
        return {
            "modo": "real" if self.estado()["todo_real"] else "stub",
            "clase_visual": visual["clase"],
            "vulnerabilidad": vuln,
            "riesgo_climatico": secuencial["probabilidad"],
            "peso_visual": peso_visual,
            "peso_secuencial": 1.0 - peso_visual,
            "score": score,
            "semaforo": semaforo(score, umbral_alerta, umbral_amarillo),
            "alerta": score >= umbral_alerta,
            "umbral_alerta": umbral_alerta,
        }

    def analizar(
        self, image: Image.Image, indice_ventana: int, nivel_ruido: float = 0.1, nivel_nubes: float = 0.3
    ) -> dict:
        """DTO completo (una llave por unidad y fusion_tardia); todo es JSON-serializable."""
        reconstruccion = self.reconstruir(image, nivel_ruido, nivel_nubes)
        return {
            **self.clasificar(image),
            "ud8_latent_vae": {"modo": reconstruccion["modo"], "metricas": reconstruccion["metricas"]},
            "ud9_sequences": self.pronosticar(indice_ventana),
            "fusion_tardia": self.fusionar(image, indice_ventana),
        }

    def escenarios_emparejados(
        self,
        split: str = "val",
        seed: int = SEED,
        peso_visual: float = PESO_VISUAL,
        umbral_alerta: float = UMBRAL_ALERTA,
        umbral_amarillo: float = UMBRAL_AMARILLO,
    ) -> dict:
        """Empareja cada imagen del split con una ventana climatica de prueba y reporta la fusion.

        Por defecto usa validacion: la prueba se toca una sola vez, al final (pasar split="test").
        """
        imagenes = self.listar_imagenes(split)
        ventanas = self.ud9.ventanas_prueba()
        asignadas = emparejar_escenarios(len(imagenes), len(ventanas["X"]), seed)
        pares = []
        for fila, idx in zip(imagenes, asignadas):
            imagen = self.cargar_imagen(fila["ruta"])
            visual = self.ud7.predict(imagen)
            riesgo = self.ud9.predict(ventanas["X"][idx])["probabilidad"]
            vuln = vulnerabilidad(visual["clase"])
            score = indice_combinado(vuln, riesgo, peso_visual, 1.0 - peso_visual)
            pares.append(
                {
                    "ruta": fila["ruta"],
                    "clase_real": fila["clase"],
                    "clase_predicha": visual["clase"],
                    "ventana": int(idx),
                    "region": ventanas["region"][idx],
                    "vulnerabilidad": vuln,
                    "riesgo_climatico": riesgo,
                    "score": score,
                    "semaforo": semaforo(score, umbral_alerta, umbral_amarillo),
                }
            )
        conteo = Counter(p["semaforo"] for p in pares)
        n = len(pares)
        por_clase: dict[str, list[float]] = {}
        for p in pares:
            por_clase.setdefault(p["clase_real"], []).append(p["score"])
        return {
            "modo": "real" if self.estado()["todo_real"] else "stub",
            "split": split,
            "seed": seed,
            "regla": "ventanas barajadas con la semilla y recorridas en ciclo",
            "n_pares": n,
            "semaforo": {c: conteo.get(c, 0) for c in ("verde", "amarillo", "rojo")},
            "tasa_alerta": conteo.get("rojo", 0) / n if n else 0.0,
            "score_medio": float(np.mean([p["score"] for p in pares])) if n else 0.0,
            "score_medio_por_clase": {c: float(np.mean(v)) for c, v in sorted(por_clase.items())},
            "acierto_visual": float(np.mean([p["clase_real"] == p["clase_predicha"] for p in pares])) if n else 0.0,
            "pares": pares,
            "limitaciones": list(LIMITACIONES),
        }

    # --- auditoria ---------------------------------------------------------------------
    def tabla_ablacion(self) -> list[dict]:
        return read_ablation()

    def auditoria_sesgos(self) -> dict:
        return {
            "modo": self.ud9.modo,
            "regiones": self.ud9.auditoria_regiones(),
            "geografica_visual": (
                "EuroSAT cubre solo Europa; no hay evaluacion por pais, asi que el sesgo geografico "
                "de la parte visual no se puede medir con estos datos."
            ),
            "limitaciones": list(LIMITACIONES),
        }

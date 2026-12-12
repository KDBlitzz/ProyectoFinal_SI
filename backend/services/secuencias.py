"""Train, evaluate, and export the Part 4 wildfire-risk sequence models."""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.config import DEVICE, EXPERIMENTS_ROOT, MODELS_ROOT, SEED
from data.datos_clima import (
    FEATURES_CLIMA,
    VENTANA_DIAS,
    EscaladorClima,
    construir_ventanas,
    preparar_datos_clima,
)


TIPOS_MODELO = ("rnn", "bilstm", "gru")
RESULTADOS_DIR = EXPERIMENTS_ROOT / "sequences"


def fijar_semilla(seed: int = SEED) -> None:
    """Seed all random generators used in the model comparison."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ModeloSecuencial(nn.Module):
    """Binary classifier backed by a simple RNN, bidirectional LSTM, or GRU."""

    def __init__(
        self,
        tipo: str = "gru",
        n_in: int = len(FEATURES_CLIMA),
        hidden: int = 32,
        capas: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        tipo = tipo.lower()
        if tipo not in TIPOS_MODELO:
            raise ValueError(f"tipo debe ser uno de {TIPOS_MODELO}; se recibió {tipo!r}.")
        if n_in <= 0 or hidden <= 0 or capas <= 0:
            raise ValueError("n_in, hidden y capas deben ser positivos.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout debe estar en el intervalo [0, 1).")

        self.tipo = tipo
        self.n_in = n_in
        self.hidden = hidden
        self.capas = capas
        self.dropout_rate = dropout
        self.bidireccional = tipo == "bilstm"
        rnn_cls = {"rnn": nn.RNN, "bilstm": nn.LSTM, "gru": nn.GRU}[tipo]
        self.rnn = rnn_cls(
            input_size=n_in,
            hidden_size=hidden,
            num_layers=capas,
            batch_first=True,
            bidirectional=self.bidireccional,
            dropout=dropout if capas > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * (2 if self.bidireccional else 1), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.n_in:
            raise ValueError(f"Entrada esperada con forma (N, L, {self.n_in}).")
        output, _ = self.rnn(x)
        return self.fc(self.drop(output[:, -1, :])).squeeze(-1)


def contar_parametros(modelo: nn.Module) -> tuple[int, int]:
    """Return total and trainable parameter counts."""
    total = sum(param.numel() for param in modelo.parameters())
    entrenables = sum(param.numel() for param in modelo.parameters() if param.requires_grad)
    return int(total), int(entrenables)


def _validar_arrays(X: np.ndarray, y: np.ndarray, nombre: str) -> None:
    if X.ndim != 3 or len(X) == 0:
        raise ValueError(f"{nombre}: X debe tener forma (N, L, F) con N mayor que cero.")
    if y.ndim != 1 or len(y) != len(X) or not np.isin(y, (0, 1)).all():
        raise ValueError(f"{nombre}: y debe contener una etiqueta binaria por ventana.")
    if not np.isfinite(X).all():
        raise ValueError(f"{nombre}: X contiene valores no finitos.")


def buscar_umbral_optimo(y_val: np.ndarray, probs_val: np.ndarray) -> tuple[float, float]:
    """Choose the threshold maximizing positive-class F1 using validation only."""
    if len(y_val) == 0 or len(y_val) != len(probs_val):
        raise ValueError("Validación debe contener etiquetas y probabilidades alineadas.")
    mejor_umbral, mejor_f1 = 0.5, -1.0
    for umbral in np.arange(0.15, 0.851, 0.01):
        valor_f1 = float(
            f1_score(y_val, (probs_val >= umbral).astype(int), zero_division=0)
        )
        if valor_f1 > mejor_f1:
            mejor_umbral, mejor_f1 = float(round(umbral, 4)), valor_f1
    return mejor_umbral, mejor_f1


@torch.no_grad()
def predecir_probabilidades(
    modelo: nn.Module,
    X: np.ndarray,
    device: torch.device = DEVICE,
    batch_size: int = 64,
) -> np.ndarray:
    """Return sigmoid probabilities for a batch of (N, L, F) windows."""
    if X.ndim != 3 or X.shape[-1] != getattr(modelo, "n_in", X.shape[-1]):
        raise ValueError("X debe tener forma (N, L, F) compatible con el modelo.")
    if not np.isfinite(X).all():
        raise ValueError("X contiene valores no finitos.")
    if len(X) == 0:
        return np.empty((0,), dtype=np.float32)
    modelo.eval()
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    resultados = []
    for (xb,) in loader:
        resultados.append(torch.sigmoid(modelo(xb.to(device))).cpu().numpy())
    return np.concatenate(resultados).astype(np.float32)


def _auc_seguro(y_true: np.ndarray, probs: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, probs))


def evaluar_particion(
    modelo: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    umbral: float = 0.5,
    device: torch.device = DEVICE,
) -> tuple[dict[str, Any], np.ndarray]:
    """Calculate classification metrics and the confusion matrix."""
    _validar_arrays(X, y, "Evaluación")
    if not 0 <= umbral <= 1:
        raise ValueError("umbral debe estar en el intervalo [0, 1].")
    probs = predecir_probabilidades(modelo, X, device=device)
    predicciones = (probs >= umbral).astype(int)
    matriz = confusion_matrix(y, predicciones, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matriz.ravel())
    metricas = {
        "umbral": float(umbral),
        "f1": float(f1_score(y, predicciones, zero_division=0)),
        "auc": _auc_seguro(y, probs),
        "precision": float(precision_score(y, predicciones, zero_division=0)),
        "recall": float(recall_score(y, predicciones, zero_division=0)),
        "accuracy": float(accuracy_score(y, predicciones)),
        "matriz_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_muestras": int(len(y)),
        "n_positivos": int(y.sum()),
    }
    return metricas, probs


def entrenar_modelo_secuencial(
    tipo: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden: int = 32,
    capas: int = 1,
    dropout: float = 0.2,
    epocas: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    usar_pos_weight: bool = True,
    seed: int = SEED,
    device: torch.device = DEVICE,
) -> tuple[ModeloSecuencial, dict[str, Any]]:
    """Train one model and retain the epoch with lowest validation loss."""
    _validar_arrays(X_train, y_train, "Entrenamiento")
    _validar_arrays(X_val, y_val, "Validación")
    if epocas <= 0 or batch_size <= 0 or lr <= 0:
        raise ValueError("epocas, batch_size y lr deben ser positivos.")
    if X_train.shape[1:] != X_val.shape[1:]:
        raise ValueError("Entrenamiento y validación deben compartir forma (L, F).")

    fijar_semilla(seed)
    modelo = ModeloSecuencial(
        tipo=tipo, n_in=X_train.shape[-1], hidden=hidden, capas=capas, dropout=dropout
    ).to(device)
    positivos = max(int(y_train.sum()), 1)
    negativos = max(int((y_train == 0).sum()), 1)
    peso_positivo = negativos / positivos if usar_pos_weight else 1.0
    criterio = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([peso_positivo], dtype=torch.float32, device=device)
    )
    optimizador = torch.optim.AdamW(
        modelo.parameters(), lr=lr, weight_decay=weight_decay
    )
    generador = torch.Generator().manual_seed(seed)
    cargador = DataLoader(
        TensorDataset(
            torch.as_tensor(X_train, dtype=torch.float32),
            torch.as_tensor(y_train, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=generador,
    )
    Xv = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_val, dtype=torch.float32, device=device)
    mejor_loss = float("inf")
    mejor_estado = copy.deepcopy(modelo.state_dict())
    mejor_epoca = 0
    loss_train_hist: list[float] = []
    loss_val_hist: list[float] = []
    f1_val_hist: list[float] = []
    inicio = time.perf_counter()

    for epoca in range(1, epocas + 1):
        modelo.train()
        perdidas = []
        for xb, yb in cargador:
            xb, yb = xb.to(device), yb.to(device)
            optimizador.zero_grad()
            perdida = criterio(modelo(xb), yb)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            optimizador.step()
            perdidas.append(float(perdida.item()))

        modelo.eval()
        with torch.no_grad():
            logits_val = modelo(Xv)
            perdida_val = float(criterio(logits_val, yv).item())
            prob_val = torch.sigmoid(logits_val).cpu().numpy()
        loss_train_hist.append(float(np.mean(perdidas)))
        loss_val_hist.append(perdida_val)
        f1_val_hist.append(
            float(f1_score(y_val, (prob_val >= 0.5).astype(int), zero_division=0))
        )
        if perdida_val < mejor_loss:
            mejor_loss = perdida_val
            mejor_estado = copy.deepcopy(modelo.state_dict())
            mejor_epoca = epoca

    modelo.load_state_dict(mejor_estado)
    probs_val = predecir_probabilidades(modelo, X_val, device=device)
    umbral, f1_optimo = buscar_umbral_optimo(y_val, probs_val)
    auc_val = _auc_seguro(y_val, probs_val)
    total, entrenables = contar_parametros(modelo)
    historial = {
        "config": {
            "modelo": f"secuencial_{tipo}",
            "tipo": tipo,
            "hidden": hidden,
            "capas": capas,
            "dropout": dropout,
            "epocas": epocas,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "pos_weight": float(peso_positivo),
            "seed": seed,
            "mejor_epoca": mejor_epoca,
            "umbral_optimo_val": umbral,
            "f1_val_optimo": f1_optimo,
            "auc_val": auc_val,
        },
        "epoca": list(range(1, epocas + 1)),
        "loss_train": loss_train_hist,
        "loss_val": loss_val_hist,
        "metrica_val": f1_val_hist,
        "tiempo_s": round(time.perf_counter() - inicio, 3),
        "parametros_totales": total,
        "parametros_entrenables": entrenables,
    }
    return modelo, historial


def exportar_modelo_secuencial(
    modelo: ModeloSecuencial,
    escalador: EscaladorClima,
    historial: dict[str, Any],
    metricas_test: dict[str, Any],
    nombre_base: str | None = None,
    L: int = VENTANA_DIAS,
) -> tuple[Path, Path]:
    """Save weights and the metadata needed to reconstruct and use the model."""
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    nombre = nombre_base or f"secuencial_{modelo.tipo}"
    ruta_pesos = MODELS_ROOT / f"{nombre}.pt"
    ruta_metadata = MODELS_ROOT / f"{nombre}.json"
    torch.save(modelo.state_dict(), ruta_pesos)
    metadata = {
        "nombre": nombre,
        "arquitectura": {
            "tipo": modelo.tipo,
            "n_in": modelo.n_in,
            "hidden": modelo.hidden,
            "capas": modelo.capas,
            "dropout": modelo.dropout_rate,
            "bidireccional": modelo.bidireccional,
        },
        "ventana_dias": L,
        "escalado": escalador.to_dict(),
        "umbral_optimo": historial["config"]["umbral_optimo_val"],
        "parametros_totales": historial["parametros_totales"],
        "parametros_entrenables": historial["parametros_entrenables"],
        "metricas_val": {
            "f1": historial["config"]["f1_val_optimo"],
            "auc": historial["config"]["auc_val"],
        },
        "metricas_test": metricas_test,
    }
    ruta_metadata.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return ruta_pesos, ruta_metadata


def cargar_modelo_secuencial(
    nombre: str = "mejor_secuencial", device: torch.device = DEVICE
) -> tuple[ModeloSecuencial, dict[str, Any]]:
    """Load exported weights and metadata for downstream dashboard inference."""
    ruta_pesos = MODELS_ROOT / f"{nombre}.pt"
    ruta_metadata = MODELS_ROOT / f"{nombre}.json"
    if not ruta_pesos.is_file() or not ruta_metadata.is_file():
        raise FileNotFoundError(f"No se encontraron {ruta_pesos} y {ruta_metadata}.")
    metadata = json.loads(ruta_metadata.read_text(encoding="utf-8"))
    arquitectura = metadata["arquitectura"]
    modelo = ModeloSecuencial(
        tipo=arquitectura["tipo"],
        n_in=arquitectura["n_in"],
        hidden=arquitectura["hidden"],
        capas=arquitectura["capas"],
        dropout=arquitectura["dropout"],
    ).to(device)
    estado = torch.load(ruta_pesos, map_location=device, weights_only=True)
    modelo.load_state_dict(estado)
    modelo.eval()
    return modelo, metadata


@torch.no_grad()
def predecir_riesgo(
    modelo: ModeloSecuencial,
    ventana: np.ndarray,
    meta: dict[str, Any] | None = None,
    device: torch.device = DEVICE,
) -> float:
    """Predict risk from a raw (30, 4) window, applying saved train scaling."""
    arr = np.asarray(ventana, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.shape != (1, VENTANA_DIAS, modelo.n_in):
        raise ValueError(
            f"ventana debe tener forma ({VENTANA_DIAS}, {modelo.n_in}) o "
            f"(1, {VENTANA_DIAS}, {modelo.n_in})."
        )
    if not np.isfinite(arr).all():
        raise ValueError("ventana contiene valores no finitos.")
    if meta is not None:
        escalador = EscaladorClima.from_dict(meta["escalado"])
        if len(escalador.features) != modelo.n_in:
            raise ValueError("El escalador serializado no coincide con el modelo.")
        arr = escalador.transform(arr)
    modelo.eval()
    tensor = torch.as_tensor(arr, dtype=torch.float32, device=device)
    return float(torch.sigmoid(modelo(tensor)).item())


def ejecutar_ablacion_modelos(
    splits: dict[str, dict[str, np.ndarray]],
    escalador: EscaladorClima,
    hidden: int = 32,
    capas: int = 1,
    dropout: float = 0.2,
    epocas: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = SEED,
    device: torch.device = DEVICE,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], str]:
    """Train all architectures, select on validation, and test only the winner."""
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test = (splits[name] for name in ("train", "val", "test"))
    modelos: dict[str, dict[str, Any]] = {}
    filas = []

    for tipo in TIPOS_MODELO:
        modelo, historial = entrenar_modelo_secuencial(
            tipo,
            train["X_scaled"],
            train["y"],
            val["X_scaled"],
            val["y"],
            hidden=hidden,
            capas=capas,
            dropout=dropout,
            epocas=epocas,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device=device,
        )
        nombre = f"secuencial_{tipo}"
        (RESULTADOS_DIR / f"{nombre}.json").write_text(
            json.dumps(historial, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        modelos[tipo] = {
            "modelo": modelo,
            "historial": historial,
        }
        filas.append(
            {
                "modelo": tipo.upper(),
                "parametros": historial["parametros_totales"],
                "tiempo_s": historial["tiempo_s"],
                "umbral_val": historial["config"]["umbral_optimo_val"],
                "f1_val": historial["config"]["f1_val_optimo"],
                "auc_val": historial["config"]["auc_val"],
                "f1_test": None,
                "auc_test": None,
                "precision_test": None,
                "recall_test": None,
            }
        )

    mejor_tipo = max(
        filas,
        key=lambda fila: (
            fila["f1_val"],
            fila["auc_val"] if fila["auc_val"] is not None else -1.0,
        ),
    )["modelo"].lower()
    mejor = modelos[mejor_tipo]
    metricas_test, probabilidades_test = evaluar_particion(
        mejor["modelo"],
        test["X_scaled"],
        test["y"],
        umbral=mejor["historial"]["config"]["umbral_optimo_val"],
        device=device,
    )
    mejor["metricas_test"] = metricas_test
    mejor["probs_test"] = probabilidades_test
    fila_mejor = next(fila for fila in filas if fila["modelo"].lower() == mejor_tipo)
    fila_mejor.update(
        {
            "f1_test": metricas_test["f1"],
            "auc_test": metricas_test["auc"],
            "precision_test": metricas_test["precision"],
            "recall_test": metricas_test["recall"],
        }
    )
    (RESULTADOS_DIR / f"secuencial_{mejor_tipo}_test.json").write_text(
        json.dumps(metricas_test, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    exportar_modelo_secuencial(
        mejor["modelo"],
        escalador,
        mejor["historial"],
        metricas_test,
        "mejor_secuencial",
        train["X"].shape[1],
    )
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RESULTADOS_DIR / "tabla_ablacion_secuencial.csv", index=False)
    return tabla, modelos, mejor_tipo


def auditoria_sesgo_geografico(
    df_completo: pd.DataFrame,
    tipo_modelo: str = "gru",
    L: int = VENTANA_DIAS,
    hidden: int = 32,
    epocas: int = 60,
    seed: int = SEED,
    device: torch.device = DEVICE,
) -> pd.DataFrame:
    """Evaluate same-region, cross-region, and joint-region training scenarios."""
    regiones = ["Bejaia", "Sidi_Bel_Abbes"]
    if not set(regiones).issubset(set(df_completo["region"].unique())):
        raise ValueError("La auditoría requiere las regiones Bejaia y Sidi_Bel_Abbes.")
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    ventanas = construir_ventanas(df_completo, L=L)
    escenarios = [
        ("Bejaia", ["Bejaia"]),
        ("Sidi_Bel_Abbes", ["Sidi_Bel_Abbes"]),
        ("Ambas", regiones),
    ]
    resultados = []

    for nombre_train, regiones_train in escenarios:
        train, val = ventanas["train"], ventanas["val"]
        mask_train = np.isin(train["regiones"], regiones_train)
        mask_val = np.isin(val["regiones"], regiones_train)
        X_train_raw, y_train = train["X"][mask_train], train["y"][mask_train]
        X_val_raw, y_val = val["X"][mask_val], val["y"][mask_val]
        escalador = EscaladorClima(FEATURES_CLIMA)
        X_train = escalador.fit_transform(X_train_raw)
        X_val = escalador.transform(X_val_raw)
        modelo, historial = entrenar_modelo_secuencial(
            tipo_modelo,
            X_train,
            y_train,
            X_val,
            y_val,
            hidden=hidden,
            epocas=epocas,
            seed=seed,
            device=device,
        )
        umbral = historial["config"]["umbral_optimo_val"]

        for region_test in regiones:
            test = ventanas["test"]
            mask_test = test["regiones"] == region_test
            X_test = escalador.transform(test["X"][mask_test])
            y_test = test["y"][mask_test]
            metricas, _ = evaluar_particion(
                modelo, X_test, y_test, umbral=umbral, device=device
            )
            resultados.append(
                {
                    "entrenamiento": nombre_train,
                    "prueba": region_test,
                    "tipo_evaluacion": (
                        "Multirregión"
                        if nombre_train == "Ambas"
                        else "Misma región"
                        if nombre_train == region_test
                        else "Transferencia cruzada"
                    ),
                    "umbral_val": umbral,
                    "f1_test": metricas["f1"],
                    "auc_test": metricas["auc"],
                    "precision_test": metricas["precision"],
                    "recall_test": metricas["recall"],
                    "n_test": metricas["n_muestras"],
                    "positivos_test": metricas["n_positivos"],
                }
            )
    auditoria = pd.DataFrame(resultados)
    auditoria.to_csv(RESULTADOS_DIR / "auditoria_sesgo_geografico.csv", index=False)
    return auditoria


def exportar_serie_y_fallos(
    splits: dict[str, dict[str, np.ndarray]],
    probs_test: np.ndarray,
    umbral: float,
    modelo_nombre: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save test predictions and a focused false-positive/false-negative table."""
    test = splits["test"]
    if len(probs_test) != len(test["y"]):
        raise ValueError("Debe existir una probabilidad por cada muestra de prueba.")
    predicciones = (probs_test >= umbral).astype(int)
    clima = test["clima_dia_t"]
    serie = pd.DataFrame(
        {
            "fecha": pd.to_datetime(test["fechas"]).strftime("%Y-%m-%d"),
            "region": test["regiones"],
            "temp": np.round(clima[:, 0], 2),
            "humedad": np.round(clima[:, 1], 2),
            "viento": np.round(clima[:, 2], 2),
            "lluvia": np.round(clima[:, 3], 2),
            "etiqueta": test["y"],
            "prob_riesgo": np.round(probs_test, 4),
            "pred_clase": predicciones,
            "umbral_usado": umbral,
            "modelo": modelo_nombre,
            "correcto": (test["y"] == predicciones).astype(int),
        }
    ).sort_values(["region", "fecha"]).reset_index(drop=True)
    errores = serie[serie["correcto"] == 0].copy()
    errores["tipo_error"] = np.where(
        errores["etiqueta"] == 1,
        "Falso negativo (incendio no alertado)",
        "Falso positivo (falsa alarma)",
    )
    errores["error_absoluto"] = np.abs(
        errores["etiqueta"] - errores["prob_riesgo"]
    ).round(4)
    errores = errores.sort_values("error_absoluto", ascending=False).reset_index(drop=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    serie.to_csv(RESULTADOS_DIR / "serie_prueba.csv", index=False)
    errores.to_csv(RESULTADOS_DIR / "analisis_fallos_clima.csv", index=False)
    return serie, errores


def ejecutar_pipeline_parte4(
    epocas: int = 60,
    hidden: int = 32,
    capas: int = 1,
    dropout: float = 0.2,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the full Part 4 workflow and save models, metrics, and test series."""
    datos, splits, escalador, manifest = preparar_datos_clima()
    tabla, modelos, mejor_tipo = ejecutar_ablacion_modelos(
        splits,
        escalador,
        hidden=hidden,
        capas=capas,
        dropout=dropout,
        epocas=epocas,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    mejor = modelos[mejor_tipo]
    serie, fallos = exportar_serie_y_fallos(
        splits,
        mejor["probs_test"],
        mejor["historial"]["config"]["umbral_optimo_val"],
        f"secuencial_{mejor_tipo}",
    )
    auditoria = auditoria_sesgo_geografico(
        datos, tipo_modelo=mejor_tipo, hidden=hidden, epocas=epocas, seed=seed
    )
    return {
        "df_completo": datos,
        "splits": splits,
        "escalador": escalador,
        "manifest_clima": manifest,
        "tabla_ablacion": tabla,
        "modelos": modelos,
        "mejor_tipo": mejor_tipo,
        "serie_prueba": serie,
        "fallos": fallos,
        "auditoria_sesgo": auditoria,
    }


if __name__ == "__main__":
    resultados = ejecutar_pipeline_parte4()
    print(resultados["tabla_ablacion"].to_string(index=False))
    print(f"Mejor modelo (selección por validación): {resultados['mejor_tipo']}")
    print(resultados["auditoria_sesgo"].to_string(index=False))

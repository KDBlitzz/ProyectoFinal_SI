"""Download and prepare the daily climate/fire series used by Part 4."""

from __future__ import annotations

import csv
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_DATA_ROOT = PROJECT_ROOT / "data" / "sequences"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"


REGIONES = {
    "Bejaia": (36.75, 5.08),
    "Sidi_Bel_Abbes": (35.19, -0.63),
}
URL_OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
URLS_ALGERIAN = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00547/Algerian_forest_fires_dataset_UPDATE.csv",
    "https://raw.githubusercontent.com/selva86/datasets/master/Algerian_forest_fires_dataset_UPDATE.csv",
)
VARS_OPEN_METEO = {
    "temperature_2m_max": "temp",
    "relative_humidity_2m_mean": "humedad",
    "wind_speed_10m_max": "viento",
    "precipitation_sum": "lluvia",
}
FEATURES_CLIMA = ["temp", "humedad", "viento", "lluvia"]
VENTANA_DIAS = 30
MANIFEST_FIELDS = (
    "ruta",
    "modalidad",
    "split",
    "tamano_kb",
    "fuente_open_data",
    "licencia",
    "ground_truth",
    "region",
)


def descargar_algerian_csv(destino: Path | None = None, forzar: bool = False) -> Path:
    """Download the source CSV, falling back to a public mirror if needed."""
    SEQUENCE_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    ruta = destino or SEQUENCE_DATA_ROOT / "Algerian_forest_fires_dataset_UPDATE.csv"
    ruta = Path(ruta)
    if ruta.is_file() and not forzar:
        return ruta

    ultimo_error: requests.RequestException | None = None
    for url in URLS_ALGERIAN:
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(response.text, encoding="utf-8")
            return ruta
        except requests.RequestException as error:
            ultimo_error = error

    raise RuntimeError(
        "No se pudo descargar Algerian Forest Fires desde UCI ni desde el espejo."
    ) from ultimo_error


def _region_de_titulo(linea: str) -> str | None:
    titulo = linea.casefold()
    if "region" not in titulo:
        return None
    if "bejaia" in titulo:
        return "Bejaia"
    if "sidi-bel" in titulo or "sidi bel" in titulo:
        return "Sidi_Bel_Abbes"
    return None


def leer_algerian(ruta_csv: Path | str | None = None) -> pd.DataFrame:
    """Parse the two-table UCI CSV into one label row per date and region."""
    ruta = descargar_algerian_csv() if ruta_csv is None else Path(ruta_csv)
    filas: list[dict[str, Any]] = []
    region_actual: str | None = None

    with ruta.open(encoding="utf-8-sig", errors="replace", newline="") as source:
        for numero, linea in enumerate(source, start=1):
            titulo = _region_de_titulo(linea)
            if titulo is not None:
                region_actual = titulo
                continue
            if region_actual is None or not linea.strip():
                continue

            partes = next(csv.reader([linea]))
            valores = [parte.strip() for parte in partes]
            if valores and valores[0].casefold() == "day":
                continue
            if len(valores) < 3 or not all(valor.isdigit() for valor in valores[:3]):
                continue

            dia, mes, anio = map(int, valores[:3])
            try:
                fecha = pd.Timestamp(year=anio, month=mes, day=dia)
            except ValueError as error:
                raise ValueError(f"Fecha inválida en línea {numero} de {ruta}: {linea.strip()}") from error

            texto = " ".join(valores).casefold()
            etiqueta_match = re.search(r"\bnot\s*fire\b|\bfire\b", texto)
            if etiqueta_match is None:
                raise ValueError(f"No se encontró la etiqueta fire/not fire en línea {numero}: {linea.strip()}")
            clase_str = "not_fire" if etiqueta_match.group(0).startswith("not") else "fire"
            filas.append(
                {
                    "fecha": fecha,
                    "region": region_actual,
                    "etiqueta": int(clase_str == "fire"),
                    "clase_str": clase_str,
                }
            )

    if not filas:
        raise ValueError(f"No se encontraron filas etiquetadas en {ruta}.")
    resultado = pd.DataFrame(filas).sort_values(["region", "fecha"]).reset_index(drop=True)
    if resultado.duplicated(["fecha", "region"]).any():
        raise ValueError("El CSV de Algerian contiene fechas duplicadas para una región.")
    return resultado


def _validar_y_completar_clima(df: pd.DataFrame, inicio: str, fin: str) -> pd.DataFrame:
    columnas = ["fecha", "region", *FEATURES_CLIMA]
    faltantes = set(columnas).difference(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas de Open-Meteo: {sorted(faltantes)}")

    df = df[columnas].copy()
    df["fecha"] = pd.to_datetime(df["fecha"], errors="raise")
    fechas = pd.date_range(inicio, fin, freq="D")
    completados = []
    for region, grupo in df.groupby("region", dropna=False, sort=False):
        if pd.isna(region) or not region:
            raise ValueError("Open-Meteo contiene una región vacía.")
        grupo = grupo.sort_values("fecha").drop_duplicates("fecha").set_index("fecha")
        grupo = grupo.reindex(fechas)
        grupo.index.name = "fecha"
        grupo["region"] = region
        grupo[FEATURES_CLIMA] = grupo[FEATURES_CLIMA].apply(
            pd.to_numeric, errors="coerce"
        )
        grupo[FEATURES_CLIMA] = grupo[FEATURES_CLIMA].interpolate(
            method="time", limit_direction="both"
        )
        if (
            grupo[FEATURES_CLIMA].isna().any().any()
            or not np.isfinite(grupo[FEATURES_CLIMA]).all().all()
        ):
            raise ValueError("Open-Meteo contiene valores climáticos faltantes o no finitos.")
        completados.append(grupo.reset_index())
    if not completados:
        raise ValueError("Open-Meteo no devolvió filas climáticas.")
    return pd.concat(completados, ignore_index=True)[columnas]


def descargar_clima_open_meteo(
    region: str,
    inicio: str = "2012-05-01",
    fin: str = "2012-09-30",
    usar_cache: bool = True,
) -> pd.DataFrame:
    """Fetch complete daily weather records, filling isolated API gaps by date."""
    if region not in REGIONES:
        raise ValueError(f"Región desconocida {region!r}; opciones: {list(REGIONES)}")
    if pd.Timestamp(inicio) > pd.Timestamp(fin):
        raise ValueError("inicio debe ser anterior o igual a fin.")

    SEQUENCE_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    cache_path = SEQUENCE_DATA_ROOT / f"open_meteo_{region}_{inicio}_{fin}.csv"
    if usar_cache and cache_path.is_file():
        cached = pd.read_csv(cache_path, parse_dates=["fecha"])
        if cached["region"].eq(region).all():
            return _validar_y_completar_clima(cached, inicio, fin)

    lat, lon = REGIONES[region]
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": inicio,
        "end_date": fin,
        "daily": ",".join(VARS_OPEN_METEO),
        "timezone": "Africa/Algiers",
    }
    response = requests.get(URL_OPEN_METEO, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload.get("daily"), dict):
        raise RuntimeError(f"Respuesta diaria inesperada de Open-Meteo para {region}.")

    daily = payload["daily"]
    expected_api_columns = {"time", *VARS_OPEN_METEO}
    if not expected_api_columns.issubset(daily):
        raise RuntimeError(
            f"Open-Meteo no devolvió todas las variables solicitadas para {region}."
        )
    df = pd.DataFrame(daily).rename(columns={"time": "fecha", **VARS_OPEN_METEO})
    df["region"] = region
    df = _validar_y_completar_clima(df, inicio, fin)
    df.to_csv(cache_path, index=False)
    return df


def construir_dataset_unificado(
    inicio_clima: str = "2012-05-01",
    fin_clima: str = "2012-09-30",
    usar_cache: bool = True,
    ruta_csv: Path | str | None = None,
    clima_por_region: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Join the daily weather series with UCI fire labels by date and region."""
    etiquetas = leer_algerian(ruta_csv)
    if clima_por_region is None:
        clima_por_region = {
            region: descargar_clima_open_meteo(
                region, inicio_clima, fin_clima, usar_cache=usar_cache
            )
            for region in REGIONES
        }
    clima = pd.concat(clima_por_region.values(), ignore_index=True)
    clima["fecha"] = pd.to_datetime(clima["fecha"])
    clima = _validar_y_completar_clima(clima, inicio_clima, fin_clima)
    if clima["region"].isna().any() or clima["region"].eq("").any():
        raise ValueError("Falta la región en una o más filas climáticas.")

    unificado = clima.merge(
        etiquetas, on=["fecha", "region"], how="left", validate="one_to_one"
    )
    fechas_etiquetadas = etiquetas[["fecha", "region"]].merge(
        clima[["fecha", "region"]], on=["fecha", "region"], how="left", indicator=True
    )
    if fechas_etiquetadas["_merge"].ne("both").any():
        raise ValueError("Hay fechas etiquetadas de Algerian fuera del rango climático.")
    return unificado.sort_values(["region", "fecha"]).reset_index(drop=True)


def asignar_particion_cronologica(
    df: pd.DataFrame,
    fecha_val_inicio: str = "2012-08-01",
    fecha_test_inicio: str = "2012-09-01",
) -> pd.DataFrame:
    """Split labeled target dates chronologically; unlabeled context is not a split."""
    t_val = pd.Timestamp(fecha_val_inicio)
    t_test = pd.Timestamp(fecha_test_inicio)
    if t_val >= t_test:
        raise ValueError("fecha_val_inicio debe ser anterior a fecha_test_inicio.")

    resultado = df.copy()
    resultado["fecha"] = pd.to_datetime(resultado["fecha"])
    condiciones = [
        resultado["etiqueta"].isna(),
        resultado["fecha"] < t_val,
        (resultado["fecha"] >= t_val) & (resultado["fecha"] < t_test),
        resultado["fecha"] >= t_test,
    ]
    resultado["particion"] = np.select(
        condiciones, ["contexto", "train", "val", "test"], default="contexto"
    )
    return resultado


def resumen_balance_clases(df: pd.DataFrame) -> pd.DataFrame:
    """Count fire/not-fire labels by region, month, and chronological split."""
    etiquetados = df[df["etiqueta"].notna()].copy()
    etiquetados["mes"] = pd.to_datetime(etiquetados["fecha"]).dt.strftime("%Y-%m")
    tabla = (
        etiquetados.groupby(["region", "particion", "mes", "clase_str"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for columna in ("fire", "not_fire"):
        if columna not in tabla:
            tabla[columna] = 0
    tabla["total"] = tabla["fire"] + tabla["not_fire"]
    tabla["pct_fire"] = (100 * tabla["fire"] / tabla["total"].clip(lower=1)).round(1)
    return tabla


class EscaladorClima:
    """Z-score scaler fitted only on the training windows."""

    def __init__(self, features: list[str] | None = None):
        self.features = list(features or FEATURES_CLIMA)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> EscaladorClima:
        if X_train.ndim != 3 or X_train.shape[0] == 0:
            raise ValueError("X_train debe tener forma (N, L, F) con N mayor que cero.")
        if X_train.shape[-1] != len(self.features):
            raise ValueError("El número de variables no coincide con features.")
        self.mean_ = X_train.mean(axis=(0, 1)).astype(np.float32)
        desviacion = X_train.std(axis=(0, 1))
        self.std_ = np.where(desviacion < 1e-8, 1.0, desviacion).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Ajusta el escalador con .fit(X_train) antes de transformar.")
        if X.ndim != 3 or X.shape[-1] != len(self.features):
            raise ValueError("X debe tener forma (N, L, F) y el mismo número de variables.")
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def to_dict(self) -> dict[str, Any]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("No se puede exportar un escalador todavía no ajustado.")
        return {
            "features": self.features,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EscaladorClima:
        obj = cls(features=data["features"])
        obj.mean_ = np.asarray(data["mean"], dtype=np.float32)
        obj.std_ = np.asarray(data["std"], dtype=np.float32)
        if obj.mean_.shape != (len(obj.features),) or obj.std_.shape != obj.mean_.shape:
            raise ValueError("Los parámetros serializados del escalador no coinciden con features.")
        if np.any(obj.std_ <= 0):
            raise ValueError("Las desviaciones del escalador deben ser positivas.")
        return obj


def construir_ventanas(
    df: pd.DataFrame,
    L: int = VENTANA_DIAS,
    incluir_dia_objetivo: bool = False,
    features: list[str] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Build per-region windows using only dates before each target by default."""
    if L <= 0:
        raise ValueError("L debe ser positivo.")
    features = list(features or FEATURES_CLIMA)
    registros: list[dict[str, Any]] = []

    for region, grupo in df.groupby("region", sort=False):
        grupo = grupo.sort_values("fecha").reset_index(drop=True)
        fechas = pd.to_datetime(grupo["fecha"])
        valores = grupo[features].to_numpy(dtype=np.float32)
        for i in range(L, len(grupo)):
            etiqueta = grupo.loc[i, "etiqueta"]
            if pd.isna(etiqueta) or grupo.loc[i, "particion"] == "contexto":
                continue
            inicio, fin = (i - L + 1, i + 1) if incluir_dia_objetivo else (i - L, i)
            ventana_fechas = fechas.iloc[inicio:fin]
            if len(ventana_fechas) != L or (
                ventana_fechas.iloc[-1] - ventana_fechas.iloc[0]
            ).days != L - 1:
                continue
            registros.append(
                {
                    "X": valores[inicio:fin],
                    "y": int(etiqueta),
                    "fecha": fechas.iloc[i],
                    "region": region,
                    "particion": grupo.loc[i, "particion"],
                    "clima_dia_t": valores[i],
                }
            )

    salida: dict[str, dict[str, np.ndarray]] = {}
    for particion in ("train", "val", "test"):
        parte = [fila for fila in registros if fila["particion"] == particion]
        salida[particion] = {
            "X": (
                np.stack([fila["X"] for fila in parte])
                if parte
                else np.empty((0, L, len(features)), dtype=np.float32)
            ),
            "y": np.asarray([fila["y"] for fila in parte], dtype=np.int64),
            "fechas": np.asarray([fila["fecha"] for fila in parte]),
            "regiones": np.asarray([fila["region"] for fila in parte]),
            "clima_dia_t": (
                np.stack([fila["clima_dia_t"] for fila in parte])
                if parte
                else np.empty((0, len(features)), dtype=np.float32)
            ),
        }
    return salida


def generar_manifest_clima(
    df: pd.DataFrame,
    ruta_manifest: Path | str = MANIFEST_PATH,
) -> pd.DataFrame:
    """Merge labeled climate target dates into the repository's shared manifest."""
    manifest_path = Path(ruta_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    etiquetados = df[df["particion"].isin(["train", "val", "test"])].copy()
    etiquetados = etiquetados.sort_values(["particion", "region", "fecha"])
    filas_clima = pd.DataFrame(
        {
            "ruta": pd.to_datetime(etiquetados["fecha"]).dt.strftime("%Y-%m-%d"),
            "modalidad": "serie_temporal",
            "split": etiquetados["particion"],
            "tamano_kb": "",
            "fuente_open_data": "Algerian Forest Fires (UCI 547) + Open-Meteo Historical",
            "licencia": "CC BY 4.0",
            "ground_truth": etiquetados["clase_str"],
            "region": etiquetados["region"],
        }
    )

    existentes: list[dict[str, str]] = []
    campos = list(MANIFEST_FIELDS)
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
            lector = csv.DictReader(source)
            if lector.fieldnames is None:
                raise ValueError(f"El manifiesto no tiene encabezado: {manifest_path}")
            campos = list(dict.fromkeys([*lector.fieldnames, *MANIFEST_FIELDS]))
            existentes = [
                fila
                for fila in lector
                if fila.get("modalidad") != "serie_temporal"
            ]

    climate_rows = filas_clima.to_dict(orient="records")
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=manifest_path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        escritor = csv.DictWriter(
            temporary, fieldnames=campos, extrasaction="ignore", lineterminator="\n"
        )
        escritor.writeheader()
        escritor.writerows(existentes)
        escritor.writerows(climate_rows)
    temporary_path.replace(manifest_path)
    return filas_clima


def preparar_datos_clima(
    fecha_val_inicio: str = "2012-08-01",
    fecha_test_inicio: str = "2012-09-01",
    L: int = VENTANA_DIAS,
    incluir_dia_objetivo: bool = False,
    usar_cache: bool = True,
    ruta_csv: Path | str | None = None,
    ruta_manifest: Path | str = MANIFEST_PATH,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], EscaladorClima, pd.DataFrame]:
    """Run acquisition, chronological splitting, windowing, scaling, and manifest merge."""
    completo = construir_dataset_unificado(usar_cache=usar_cache, ruta_csv=ruta_csv)
    completo = asignar_particion_cronologica(
        completo,
        fecha_val_inicio=fecha_val_inicio,
        fecha_test_inicio=fecha_test_inicio,
    )
    ventanas = construir_ventanas(
        completo, L=L, incluir_dia_objetivo=incluir_dia_objetivo
    )
    escalador = EscaladorClima(FEATURES_CLIMA)
    ventanas["train"]["X_scaled"] = escalador.fit_transform(ventanas["train"]["X"])
    for split in ("val", "test"):
        ventanas[split]["X_scaled"] = escalador.transform(ventanas[split]["X"])
    manifest_clima = generar_manifest_clima(completo, ruta_manifest=ruta_manifest)
    return completo, ventanas, escalador, manifest_clima


if __name__ == "__main__":
    datos, particiones, _, manifest = preparar_datos_clima()
    print(resumen_balance_clases(datos).to_string(index=False))
    for nombre in ("train", "val", "test"):
        X = particiones[nombre]["X_scaled"]
        y = particiones[nombre]["y"]
        print(f"{nombre}: X={X.shape}; incendios={int(y.sum())}/{len(y)}")
    print(f"Filas de clima agregadas al manifiesto: {len(manifest)}")

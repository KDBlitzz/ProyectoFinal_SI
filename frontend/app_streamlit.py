"""Capa 3 - Tablero ambiental (Streamlit). Solo llama a RNAPBackendService.

Ejecutar desde la raiz del repositorio:  streamlit run frontend/app_streamlit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from backend.config import CLASS_NAMES, EXPERIMENTS_ROOT, FIGURES_ROOT
from backend.pipeline import (
    PESO_VISUAL,
    UMBRAL_ALERTA,
    UMBRAL_AMARILLO,
    VULNERABILIDAD_POR_CLASE,
    RNAPBackendService,
)

COLORES = {"verde": "#2e7d32", "amarillo": "#f9a825", "rojo": "#c62828"}

st.set_page_config(page_title="Monitor satelital y climatico", layout="wide")


@st.cache_resource
def obtener_servicio() -> RNAPBackendService:
    return RNAPBackendService()


@st.cache_data(show_spinner=False)
def _imagenes(split: str) -> list[dict]:
    return obtener_servicio().listar_imagenes(split)


def _probabilidades(df_probs: dict) -> pd.DataFrame:
    return pd.Series(df_probs, name="probabilidad").sort_values(ascending=False).to_frame()


def _semaforo_html(color: str, score: float) -> str:
    return (
        f"<div style='background:{COLORES[color]};color:white;padding:1.2rem;border-radius:10px;"
        f"text-align:center;font-size:1.6rem;font-weight:700'>{color.upper()} &middot; {score:.2f}</div>"
    )


def _mostrar_figuras(figuras: tuple[tuple[str, str], ...]) -> None:
    disponibles = [(titulo, FIGURES_ROOT / archivo) for titulo, archivo in figuras]
    disponibles = [(titulo, ruta) for titulo, ruta in disponibles if ruta.is_file()]
    if not disponibles:
        st.info("Aun no hay figuras disponibles.")
        return
    for inicio in range(0, len(disponibles), 2):
        columnas = st.columns(2)
        for columna, (titulo, ruta) in zip(columnas, disponibles[inicio : inicio + 2]):
            columna.image(str(ruta), caption=titulo, use_container_width=True)


def _tablas_por_unidad(filas: list[dict]) -> None:
    unidades = ("UD6", "UD7", "UD8", "UD9")
    for pestana, unidad in zip(st.tabs(list(unidades)), unidades):
        with pestana:
            propias = [f for f in filas if f["Unidad"] == unidad]
            if propias:
                st.caption("Filas de ablation_summary.csv (el sufijo _val indica validacion).")
                st.dataframe(pd.DataFrame(propias), use_container_width=True, hide_index=True)
            else:
                st.info(f"Sin filas de {unidad} en ablation_summary.csv.")
            prefijo = unidad.lower()
            archivos = sorted(EXPERIMENTS_ROOT.glob(f"{prefijo}_*.csv"))
            if unidad == "UD9":
                archivos += sorted((EXPERIMENTS_ROOT / "sequences").glob("*.csv"))
            for archivo in archivos:
                with st.expander(archivo.name):
                    st.dataframe(pd.read_csv(archivo), use_container_width=True, hide_index=True)


def _conteo_fusion() -> None:
    st.subheader("Fusion en escenarios emparejados (prueba)")
    if estado["stubs"]:
        st.info("El conteo se habilita cuando los cuatro servicios usan modelo real.")
        return
    st.caption(
        f"Pesos y umbrales fijos: visual {PESO_VISUAL}, alerta {UMBRAL_ALERTA}, amarillo {UMBRAL_AMARILLO}. "
        "No dependen de los controles de la pestana de riesgo."
    )
    if st.button("Calcular conteo en prueba"):
        with st.spinner("Clasificando las imagenes de prueba..."):
            st.session_state["conteo_prueba"] = servicio.escenarios_emparejados("test")
    escenarios = st.session_state.get("conteo_prueba")
    if escenarios:
        for columna, color in zip(st.columns(3), COLORES):
            columna.metric(color.capitalize(), escenarios["semaforo"][color])
        st.caption(
            f"{escenarios['n_pares']} pares, semilla {escenarios['seed']}, "
            f"tasa de alerta {escenarios['tasa_alerta']:.1%}."
        )


servicio = obtener_servicio()
estado = servicio.estado()

st.title("Monitor satelital y climatico de deforestacion e incendios")
if estado["stubs"]:
    st.warning(
        "Modo demostracion: estos servicios aun no tienen modelo real y sus cifras no son "
        "resultados: " + ", ".join(estado["stubs"])
    )

with st.sidebar:
    st.header("Imagen")
    split = st.radio("Particion", ["val", "test"], horizontal=True, help="La prueba se reserva para la demo final.")
    imagenes = _imagenes(split)
    clase_filtro = st.selectbox("Clase real", ["(todas)", *CLASS_NAMES])
    opciones = [i for i in imagenes if clase_filtro in ("(todas)", i["clase"])]
    if not opciones:
        st.error("No hay imagenes para ese filtro.")
        st.stop()
    posicion = st.slider("Imagen", 1, len(opciones), 1) - 1
    elegida = opciones[posicion]
    subida = st.file_uploader("...o sube un parche", type=["jpg", "jpeg", "png"])

    st.header("Ventana climatica")
    ventanas = servicio.ventanas_climaticas()
    indice_ventana = st.slider("Ventana de 30 dias", 0, len(ventanas["X"]) - 1, 0)
    st.caption(f"Region: {ventanas['region'][indice_ventana]}")

if subida is not None:
    from PIL import Image

    imagen = Image.open(subida).convert("RGB")
    etiqueta_real = "(subida por el usuario)"
else:
    imagen = servicio.cargar_imagen(elegida["ruta"])
    etiqueta_real = elegida["clase"]

tab_visor, tab_reconstruccion, tab_riesgo, tab_estadisticas, tab_auditoria = st.tabs(
    ["Visor satelital", "Reconstruccion DAE/VAE", "Pronostico de riesgo", "Estadisticas", "Auditoria"]
)

with tab_visor:
    resultado = servicio.clasificar(imagen)
    col_img, col_cam = st.columns(2)
    col_img.image(imagen.resize((256, 256)), caption=f"Clase real: {etiqueta_real}")
    col_cam.image(servicio.gradcam_superpuesto(imagen).resize((256, 256)), caption="Grad-CAM (CNN)")
    col_a, col_b = st.columns(2)
    for columna, clave, titulo in (
        (col_a, "ud6_cnn", "CNN residual desde cero"),
        (col_b, "ud7_transfer_lora", "Mejor modelo de transfer"),
    ):
        salida = resultado[clave]
        columna.subheader(titulo)
        columna.metric("Clase predicha", salida["clase"], f"confianza {salida['confianza']:.0%}")
        columna.bar_chart(_probabilidades(salida["probabilidades"]))

with tab_reconstruccion:
    col_r, col_n = st.columns(2)
    ruido = col_r.slider("Ruido gaussiano (sigma)", 0.0, 0.5, 0.10, 0.01)
    nubes = col_n.slider("Nubes sinteticas", 0.0, 1.0, 0.30, 0.05)
    recon = servicio.reconstruir(imagen, ruido, nubes)
    columnas = st.columns(4)
    for columna, clave, titulo in zip(
        columnas, ("limpia", "ruidosa", "dae", "vae"), ("Limpio", "Con ruido y nubes", "DAE", "VAE")
    ):
        columna.image(recon[clave].resize((192, 192)), caption=titulo)
    tabla = pd.DataFrame(recon["metricas"]).T.rename(columns={"psnr": "PSNR (dB)", "mse": "MSE"})
    st.dataframe(tabla.rename(index={"ruidosa": "Sin reconstruir (linea base)"}))
    st.caption("PSNR y MSE contra el parche limpio; la linea base es no hacer nada.")
    latente = servicio.espacio_latente()
    if latente is None:
        st.info("El espacio latente (t-SNE) se mostrara cuando la Parte 3 entregue los modelos.")
    else:
        st.scatter_chart(pd.DataFrame(latente), x="x", y="y", color="clase")

with tab_riesgo:
    col_w, col_u = st.columns(2)
    peso_visual = col_w.slider("Peso visual (el secuencial es 1 - peso)", 0.0, 1.0, PESO_VISUAL, 0.05)
    umbral_alerta = col_u.slider("Umbral de alerta", 0.0, 1.0, UMBRAL_ALERTA, 0.05)
    umbral_amarillo = min(UMBRAL_AMARILLO, umbral_alerta)
    fusion = servicio.fusionar(imagen, indice_ventana, peso_visual, umbral_alerta, umbral_amarillo)
    col_s, col_d = st.columns([1, 2])
    col_s.markdown(_semaforo_html(fusion["semaforo"], fusion["score"]), unsafe_allow_html=True)
    col_d.write(
        f"**score = {fusion['peso_visual']:.2f} x vulnerabilidad ({fusion['vulnerabilidad']:.2f}, "
        f"clase {fusion['clase_visual']}) + {fusion['peso_secuencial']:.2f} x riesgo climatico "
        f"({fusion['riesgo_climatico']:.2f})**"
    )
    st.caption("Los pesos y umbrales se ajustan en validacion. Alerta si score >= umbral.")
    with st.expander("Vulnerabilidad por clase"):
        st.dataframe(pd.Series(VULNERABILIDAD_POR_CLASE, name="vulnerabilidad").to_frame())

    st.subheader("Escenarios de prueba emparejados")
    usar_prueba = st.checkbox("Usar la particion de prueba (se toca una sola vez, al final)")
    if st.button("Calcular escenarios"):
        st.session_state["escenarios"] = servicio.escenarios_emparejados(
            "test" if usar_prueba else "val", peso_visual=peso_visual, umbral_alerta=umbral_alerta,
            umbral_amarillo=umbral_amarillo,
        )
    escenarios = st.session_state.get("escenarios")
    if escenarios:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pares", escenarios["n_pares"])
        c2.metric("Verde / amarillo / rojo", " / ".join(str(escenarios["semaforo"][c]) for c in COLORES))
        c3.metric("Tasa de alerta", f"{escenarios['tasa_alerta']:.1%}")
        c4.metric("Score medio", f"{escenarios['score_medio']:.2f}")
        st.dataframe(pd.DataFrame(escenarios["pares"]).drop(columns=["ruta"]))
        st.caption(f"Particion {escenarios['split']}, semilla {escenarios['seed']}: {escenarios['regla']}.")

with tab_estadisticas:
    tab_resultados, tab_anexos = st.tabs(["Imagenes / resultados", "Anexos"])
    with tab_resultados:
        st.subheader("Tabla consolidada")
        ablacion = servicio.tabla_ablacion()
        if ablacion:
            st.dataframe(pd.DataFrame(ablacion), use_container_width=True)
        else:
            st.info("Aun no hay resultados en experiments/ablation_summary.csv.")
        st.subheader("Tablas por unidad")
        _tablas_por_unidad(ablacion)
        _conteo_fusion()
        st.subheader("Figuras de prueba")
        principales = (
            ("Ablacion consolidada", "fig_ablacion_rnap.png"),
            ("Matriz de confusion (prueba) - UD6", "ud6_confusion_test.png"),
            ("Grad-CAM (prueba) - UD6", "ud6_gradcam_test.png"),
            ("Fallos con Grad-CAM (prueba) - UD6", "ud6_gradcam_fallos_test.png"),
            ("Matrices de confusion (prueba) - UD7", "ud7_test_confusion.png"),
            ("Fallos (prueba) - UD7", "ud7_test_fallos.png"),
            ("Auditoria por region - UD9", "ud9_auditoria.png"),
        )
        listadas = {archivo for _, archivo in principales}
        otras = tuple(
            (ruta.stem.replace("_", " "), ruta.name)
            for ruta in sorted(FIGURES_ROOT.glob("*test*.png"))
            if ruta.name not in listadas
        )
        _mostrar_figuras(principales + otras)
        faltan = [archivo for _, archivo in principales if not (FIGURES_ROOT / archivo).is_file()]
        if faltan:
            st.warning("Figuras que faltan: " + ", ".join(faltan))
        st.subheader("Curvas de entrenamiento y validacion")
        _mostrar_figuras(
            (
                ("Curvas de entrenamiento - UD6", "ud6_curvas_h2.png"),
                ("Curvas de entrenamiento - UD7", "ud7_curvas_h2.png"),
                ("Resultados de autoencoders - UD8", "ud8_curvas.png"),
                ("Curvas secuenciales - UD9", "ud9_curvas_h2.png"),
            )
        )
    with tab_anexos:
        st.subheader("Anexos visuales")
        _mostrar_figuras(
            (
                ("Matriz de confusion (validacion) - UD6", "ud6_confusion_val.png"),
                ("Grad-CAM (validacion) - UD6", "ud6_gradcam_val.png"),
                ("Reconstrucciones - UD8", "ud8_reconstrucciones_h2.png"),
                ("Espacio latente t-SNE - UD8", "ud8_tsne.png"),
                ("Fallos de validacion - UD8", "ud8_val_fallos.png"),
                ("Corrupcion de imagenes - UD8", "ud8_hito1_corrupcion.png"),
            )
        )

with tab_auditoria:
    st.subheader("Tabla de ablacion")
    ablacion = servicio.tabla_ablacion()
    if ablacion:
        st.dataframe(pd.DataFrame(ablacion))
    else:
        st.info("Aun no hay filas en experiments/ablation_summary.csv.")
    figura = FIGURES_ROOT / "fig_ablacion_rnap.png"
    if figura.is_file():
        st.image(str(figura), caption="Ablacion consolidada")

    st.subheader("Sesgo geografico")
    auditoria = servicio.auditoria_sesgos()
    if auditoria["regiones"]:
        st.dataframe(pd.DataFrame(auditoria["regiones"]))
    else:
        st.info("La auditoria por region (entrenar en una, probar en la otra) la entrega la Parte 4.")
    st.write(auditoria["geografica_visual"])
    st.subheader("Limitaciones")
    for texto in auditoria["limitaciones"]:
        st.markdown(f"- {texto}")

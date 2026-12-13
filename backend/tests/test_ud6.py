import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend.config import CLASS_NAMES, IMG_SIZE_CNN
from backend.services.ud6_cnn import (
    ANCHOS,
    DROPOUT_P,
    BloqueResidual,
    UD6Service,
    calcular_gradcam,
    construir_cnn,
    contar_parametros,
    guardar_modelo,
)


def _imagen(lado: int = 64, semilla: int = 0) -> Image.Image:
    rng = np.random.default_rng(semilla)
    return Image.fromarray(rng.integers(0, 256, size=(lado, lado, 3), dtype=np.uint8), "RGB")


def _metadatos() -> dict:
    return {
        "modelo": "ud6_cnn",
        "anchos": list(ANCHOS),
        "dropout_p": DROPOUT_P,
        "tamano_entrada": IMG_SIZE_CNN,
        "media": [0.5, 0.5, 0.5],
        "desv": [0.25, 0.25, 0.25],
        "clases": list(CLASS_NAMES),
    }


class ArquitecturaTests(unittest.TestCase):
    def test_bloque_residual_conserva_o_reduce_el_mapa(self):
        x = torch.zeros(2, 32, 16, 16)
        self.assertEqual(BloqueResidual(32, 32)(x).shape, (2, 32, 16, 16))
        self.assertEqual(BloqueResidual(32, 64, stride=2)(x).shape, (2, 64, 8, 8))

    def test_la_red_devuelve_un_logit_por_clase_y_mapas_de_16(self):
        modelo = construir_cnn().eval()
        x = torch.zeros(2, 3, IMG_SIZE_CNN, IMG_SIZE_CNN)
        self.assertEqual(modelo(x).shape, (2, len(CLASS_NAMES)))
        self.assertEqual(modelo.extraer(x).shape, (2, ANCHOS[-1], 16, 16))

    def test_todos_los_parametros_son_entrenables(self):
        conteo = contar_parametros(construir_cnn())
        self.assertEqual(conteo["parametros_totales"], conteo["parametros_entrenables"])
        self.assertEqual(conteo["pct_entrenables"], 100.0)
        self.assertLess(conteo["parametros_totales"], 2_000_000)


class GradCamTests(unittest.TestCase):
    def test_mapa_del_tamano_de_la_entrada_y_en_rango(self):
        torch.manual_seed(0)
        modelo = construir_cnn().eval()
        x = torch.randn(1, 3, IMG_SIZE_CNN, IMG_SIZE_CNN)
        mapa, clase = calcular_gradcam(modelo, x)
        self.assertEqual(mapa.shape, (IMG_SIZE_CNN, IMG_SIZE_CNN))
        self.assertGreaterEqual(float(mapa.min()), 0.0)
        self.assertLessEqual(float(mapa.max()), 1.0)
        self.assertEqual(clase, int(modelo(x).argmax()))

    def test_no_deja_hooks_ni_cambia_el_modo_del_modelo(self):
        modelo = construir_cnn().train()
        calcular_gradcam(modelo, torch.randn(1, 3, IMG_SIZE_CNN, IMG_SIZE_CNN), clase=3)
        self.assertTrue(modelo.training)
        capa = modelo.etapas[-1]
        self.assertEqual(len(capa._forward_hooks), 0)
        self.assertEqual(len(capa._backward_hooks), 0)

    def test_rechaza_un_lote_de_varias_imagenes(self):
        with self.assertRaises(ValueError):
            calcular_gradcam(construir_cnn(), torch.zeros(2, 3, IMG_SIZE_CNN, IMG_SIZE_CNN))


class ServicioTests(unittest.TestCase):
    def test_sin_checkpoint_responde_en_modo_stub(self):
        with tempfile.TemporaryDirectory() as carpeta:
            servicio = UD6Service(raiz_modelos=carpeta)
            self.assertEqual(servicio.modo, "stub")
            self.assertEqual(set(servicio.predict(_imagen())), {"clase", "confianza", "probabilidades"})
            self.assertEqual(servicio.gradcam(_imagen()).shape, (64, 64))

    def test_con_checkpoint_responde_en_modo_real_con_el_contrato(self):
        with tempfile.TemporaryDirectory() as carpeta:
            torch.manual_seed(0)
            guardar_modelo(construir_cnn(), _metadatos(), raiz=Path(carpeta))
            servicio = UD6Service(raiz_modelos=carpeta)
            self.assertEqual(servicio.modo, "real")
            imagen = _imagen()
            salida = servicio.predict(imagen)
            self.assertEqual(set(salida), {"clase", "confianza", "probabilidades"})
            self.assertIn(salida["clase"], CLASS_NAMES)
            self.assertEqual(set(salida["probabilidades"]), set(CLASS_NAMES))
            self.assertAlmostEqual(sum(salida["probabilidades"].values()), 1.0, places=4)
            self.assertAlmostEqual(salida["confianza"], max(salida["probabilidades"].values()), places=6)
            self.assertEqual(servicio.predict(imagen), salida)  # misma imagen, misma respuesta
            mapa = servicio.gradcam(imagen)
            self.assertEqual(mapa.shape, (64, 64))
            self.assertEqual(mapa.dtype, np.float32)
            self.assertTrue(((mapa >= 0) & (mapa <= 1)).all())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import backend.services.secuencias as secuencias
from data.datos_clima import EscaladorClima
from backend.services.secuencias import (
    ModeloSecuencial,
    buscar_umbral_optimo,
    entrenar_modelo_secuencial,
    evaluar_particion,
    predecir_riesgo,
)


class SecuenciasTests(unittest.TestCase):
    def test_all_architectures_return_one_logit_per_window(self):
        inputs = torch.zeros((3, 30, 4), dtype=torch.float32)
        for kind in ("rnn", "bilstm", "gru"):
            with self.subTest(kind=kind):
                model = ModeloSecuencial(tipo=kind)
                self.assertEqual(model(inputs).shape, (3,))

    def test_threshold_is_selected_from_validation_probabilities(self):
        threshold, score = buscar_umbral_optimo(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.4, 0.55, 0.9]),
        )

        self.assertGreaterEqual(threshold, 0.15)
        self.assertLessEqual(threshold, 0.85)
        self.assertEqual(score, 1.0)

    def test_evaluation_reports_auc_and_refuses_empty_partitions(self):
        model = ModeloSecuencial(tipo="gru")
        inputs = np.zeros((4, 30, 4), dtype=np.float32)
        metrics, probabilities = evaluar_particion(
            model, inputs, np.array([0, 0, 1, 1]), device=torch.device("cpu")
        )

        self.assertEqual(len(probabilities), 4)
        self.assertIsNotNone(metrics["auc"])
        with self.assertRaisesRegex(ValueError, "mayor que cero"):
            evaluar_particion(
                model,
                np.empty((0, 30, 4), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                device=torch.device("cpu"),
            )

    def test_dashboard_prediction_accepts_only_a_single_thirty_day_window(self):
        model = ModeloSecuencial(tipo="gru")
        probability = predecir_riesgo(
            model, np.zeros((30, 4), dtype=np.float32), device=torch.device("cpu")
        )

        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        with self.assertRaisesRegex(ValueError, "ventana debe tener forma"):
            predecir_riesgo(
                model, np.zeros((29, 4), dtype=np.float32), device=torch.device("cpu")
            )

    def test_trained_model_export_load_and_scaled_dashboard_inference(self):
        rng = np.random.default_rng(42)
        raw_train = rng.normal(size=(8, 30, 4)).astype(np.float32)
        raw_val = rng.normal(size=(4, 30, 4)).astype(np.float32)
        y_train = np.array([0, 1] * 4, dtype=np.int64)
        y_val = np.array([0, 1, 0, 1], dtype=np.int64)
        scaler = EscaladorClima()
        train = scaler.fit_transform(raw_train)
        val = scaler.transform(raw_val)
        model, history = entrenar_modelo_secuencial(
            "gru",
            train,
            y_train,
            val,
            y_val,
            hidden=4,
            epocas=2,
            batch_size=4,
            seed=42,
            device=torch.device("cpu"),
        )
        metrics, _ = evaluar_particion(
            model, val, y_val, device=torch.device("cpu")
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            original_models_root = secuencias.MODELS_ROOT
            secuencias.MODELS_ROOT = Path(temporary_directory)
            try:
                secuencias.exportar_modelo_secuencial(
                    model, scaler, history, metrics, "test_model", L=30
                )
                restored, metadata = secuencias.cargar_modelo_secuencial(
                    "test_model", device=torch.device("cpu")
                )
                prediction = predecir_riesgo(
                    restored, raw_val[0], metadata, device=torch.device("cpu")
                )
            finally:
                secuencias.MODELS_ROOT = original_models_root

        self.assertGreaterEqual(prediction, 0.0)
        self.assertLessEqual(prediction, 1.0)


if __name__ == "__main__":
    unittest.main()

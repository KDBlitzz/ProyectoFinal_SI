import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import backend.services.ud9_sequences as ud9_sequences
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

    def test_dashboard_service_loads_test_shards_and_audits_regions(self):
        features = ("temp", "humedad", "viento", "lluvia")
        columns = [
            f"{feature}_lag_{lag:02d}"
            for lag in range(30, 0, -1)
            for feature in features
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            sequences_root = root / "data" / "sequences"
            sequences_root.mkdir(parents=True)
            experiments_root = root / "experiments" / "sequences"
            experiments_root.mkdir(parents=True)
            models_root = root / "models"
            models_root.mkdir()

            shard_path = sequences_root / "clima_sidi_bel_abbes_test.csv"
            rows = []
            for date, region, label in (
                ("2012-09-01", "Sidi_Bel_Abbes", 1),
                ("2012-09-02", "Bejaia", 0),
            ):
                row = {
                    "fecha_objetivo": date,
                    "region": region,
                    "etiqueta": label,
                }
                row.update(dict(zip(columns, np.arange(120, dtype=float))))
                rows.append(row)
            with shard_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["fecha_objetivo", "region", "etiqueta", *columns],
                )
                writer.writeheader()
                writer.writerows(rows)

            audit_path = experiments_root / "auditoria_sesgo_geografico.csv"
            with audit_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["entrenamiento", "prueba", "f1_test", "auc_test"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "entrenamiento": "Ambas",
                        "prueba": "Sidi_Bel_Abbes",
                        "f1_test": "0.7",
                        "auc_test": "nan",
                    }
                )

            with (
                patch.object(ud9_sequences, "SEQUENCE_DATA_ROOT", sequences_root),
                patch.object(ud9_sequences, "EXPERIMENTS_ROOT", root / "experiments"),
                patch.object(ud9_sequences, "MODELS_ROOT", models_root),
            ):
                service = ud9_sequences.UD9Service()
                windows = service.ventanas_prueba()
                prediction = service.predict(windows["X"][0])
                audit = service.auditoria_regiones()

        self.assertEqual(service.modo, "stub")
        self.assertEqual(windows["X"].shape, (2, 30, 4))
        self.assertEqual(windows["y"].tolist(), [1, 0])
        self.assertEqual(windows["region"], ["Sidi Bel-Abbes", "Bejaia"])
        self.assertEqual(set(prediction), {"modelo", "probabilidad", "umbral", "alerta"})
        self.assertEqual(audit[0]["probado_en"], "Sidi Bel-Abbes")
        self.assertIsNone(audit[0]["auc"])


if __name__ == "__main__":
    unittest.main()

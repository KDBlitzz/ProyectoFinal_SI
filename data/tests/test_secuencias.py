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

    def test_model_comparison_uses_validation_for_selection_and_tests_only_winner(self):
        labels = {
            "train": np.array([0, 1, 0, 1]),
            "val": np.array([0, 1, 0, 1]),
            "test": np.array([1, 1, 0]),
        }
        splits = {
            name: {
                "X": np.zeros((len(y), 30, 4), dtype=np.float32),
                "X_scaled": np.zeros((len(y), 30, 4), dtype=np.float32),
                "y": y,
            }
            for name, y in labels.items()
        }
        validation_results = {
            "rnn": (0.6, 0.8),
            "bilstm": (0.7, 0.7),
            "gru": (0.7, 0.9),
        }

        def fake_train(tipo, X_train, y_train, X_val, y_val, **options):
            self.assertEqual(len(X_train), len(y_train))
            self.assertEqual(len(X_val), len(y_val))
            self.assertIn("seed", options)
            f1_val, auc_val = validation_results[tipo]
            historial = {
                "config": {
                    "umbral_optimo_val": 0.4,
                    "f1_val_optimo": f1_val,
                    "auc_val": auc_val,
                },
                "epoca": [1],
                "loss_train": [0.8],
                "loss_val": [0.7],
                "metrica_val": [f1_val],
                "tiempo_s": 1.0,
                "parametros_totales": 10,
                "parametros_entrenables": 10,
            }
            return ModeloSecuencial(tipo=tipo, hidden=2, dropout=0.0), historial

        test_metrics = {
            "f1": 0.75,
            "auc": 0.82,
            "precision": 0.8,
            "recall": 0.7,
        }
        test_probabilities = np.array([0.8, 0.7, 0.2], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            results_root = Path(temporary_directory) / "results"
            with (
                patch.object(secuencias, "RESULTADOS_DIR", results_root),
                patch.object(
                    secuencias, "entrenar_modelo_secuencial", side_effect=fake_train
                ),
                patch.object(
                    secuencias,
                    "evaluar_particion",
                    return_value=(test_metrics, test_probabilities),
                ) as evaluate,
                patch.object(secuencias, "exportar_modelo_secuencial") as export,
            ):
                table, models, winner = secuencias.ejecutar_ablacion_modelos(
                    splits, EscaladorClima()
                )

        self.assertEqual(winner, "gru")
        self.assertEqual(evaluate.call_count, 1)
        np.testing.assert_array_equal(
            evaluate.call_args.args[1], splits["test"]["X_scaled"]
        )
        np.testing.assert_array_equal(evaluate.call_args.args[2], labels["test"])
        self.assertIn("metricas_test", models["gru"])
        self.assertNotIn("metricas_test", models["rnn"])
        self.assertEqual(export.call_count, 1)
        self.assertEqual(export.call_args.args[4], "mejor_secuencial")
        self.assertEqual(
            table.set_index("modelo").loc["GRU", "f1_test"], test_metrics["f1"]
        )
        self.assertTrue(np.isnan(table.set_index("modelo").loc["RNN", "f1_test"]))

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

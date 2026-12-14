import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data.datos_clima import (
    EscaladorClima,
    asignar_particion_cronologica,
    construir_dataset_unificado,
    construir_ventanas,
    guardar_ventanas_csv,
    generar_manifest_clima,
    leer_algerian,
)


class DatosClimaTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.labels_path = self.root / "algerian.csv"
        self.labels_path.write_text(
            "Bejaia Region Dataset\n"
            "day,month,year,Temperature,RH,Ws,Rain,Classes\n"
            "31,5,2012,25,40,10,0,not fire\n"
            "1,6,2012,26,35,12,,fire\n"
            "Sidi-Bel Abbes Region Dataset\n"
            "day,month,year,Temperature,RH,Ws,Rain,Classes\n"
            "31,5,2012,24,45,8,0,not fire\n"
            "1,6,2012,27,30,14,,fire\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_reads_both_regions_and_a_label_with_blank_weather_field(self):
        labels = leer_algerian(self.labels_path)

        self.assertEqual(len(labels), 4)
        self.assertEqual(set(labels["region"]), {"Bejaia", "Sidi_Bel_Abbes"})
        self.assertEqual(labels["etiqueta"].tolist(), [0, 1, 0, 1])
        self.assertEqual(set(labels["clase_str"]), {"fire", "not_fire"})

    def test_unifies_region_series_without_losing_either_region(self):
        dates = pd.date_range("2012-05-01", "2012-06-02", freq="D")
        climate = {
            region: pd.DataFrame(
                {
                    "fecha": dates,
                    "region": region,
                    "temp": np.arange(len(dates), dtype=float),
                    "humedad": 40.0,
                    "viento": 10.0,
                    "lluvia": 0.0,
                }
            )
            for region in ("Bejaia", "Sidi_Bel_Abbes")
        }

        merged = construir_dataset_unificado(
            inicio_clima="2012-05-01",
            fin_clima="2012-06-02",
            ruta_csv=self.labels_path,
            clima_por_region=climate,
        )

        self.assertEqual(len(merged), 2 * len(dates))
        self.assertEqual(merged.groupby("region")["fecha"].count().to_dict(), {
            "Bejaia": len(dates),
            "Sidi_Bel_Abbes": len(dates),
        })
        self.assertEqual(int(merged["etiqueta"].notna().sum()), 4)

    def test_windows_use_only_days_before_the_target_and_split_by_target_date(self):
        dates = pd.date_range("2012-05-01", periods=35, freq="D")
        rows = pd.DataFrame(
            {
                "fecha": dates,
                "region": "Bejaia",
                "temp": np.arange(35, dtype=np.float32),
                "humedad": 40.0,
                "viento": 10.0,
                "lluvia": 0.0,
                "etiqueta": [np.nan] * 30 + [0, 1, 0, 1, 0],
                "clase_str": [None] * 30 + ["not_fire", "fire", "not_fire", "fire", "not_fire"],
            }
        )
        split = asignar_particion_cronologica(
            rows, fecha_val_inicio="2012-06-01", fecha_test_inicio="2012-06-03"
        )
        windows = construir_ventanas(split, L=30)

        self.assertEqual(len(windows["train"]["y"]), 1)
        self.assertEqual(len(windows["val"]["y"]), 2)
        self.assertEqual(len(windows["test"]["y"]), 2)
        self.assertEqual(windows["train"]["X"][0, -1, 0], 29.0)
        self.assertEqual(windows["train"]["clima_dia_t"][0, 0], 30.0)
        self.assertEqual(windows["train"]["y"][0], 0)

    def test_default_split_is_chronological_and_approximates_seventy_fifteen_fifteen(self):
        dates = pd.date_range("2012-06-01", "2012-09-30", freq="D")
        rows = pd.concat(
            [
                pd.DataFrame(
                    {
                        "fecha": dates,
                        "region": region,
                        "etiqueta": 0,
                    }
                )
                for region in ("Bejaia", "Sidi_Bel_Abbes")
            ],
            ignore_index=True,
        )

        split = asignar_particion_cronologica(rows)

        self.assertEqual(
            split.groupby(["region", "particion"]).size().to_dict(),
            {
                (region, particion): count
                for region in ("Bejaia", "Sidi_Bel_Abbes")
                for particion, count in (("train", 86), ("val", 18), ("test", 18))
            },
        )
        self.assertTrue(
            split.loc[split["particion"] == "train", "fecha"].max()
            < split.loc[split["particion"] == "val", "fecha"].min()
        )
        self.assertTrue(
            split.loc[split["particion"] == "val", "fecha"].max()
            < split.loc[split["particion"] == "test", "fecha"].min()
        )

    def test_scaler_uses_training_windows_and_handles_constant_features(self):
        train = np.array([[[1.0, 4.0]], [[3.0, 4.0]]], dtype=np.float32)
        scaler = EscaladorClima(["temp", "lluvia"]).fit(train)
        transformed = scaler.transform(np.array([[[5.0, 4.0]]], dtype=np.float32))

        np.testing.assert_allclose(scaler.mean_, [2.0, 4.0])
        np.testing.assert_allclose(scaler.std_, [1.0, 1.0])
        np.testing.assert_allclose(transformed, [[[3.0, 0.0]]])

    def test_manifest_merge_preserves_vision_rows_and_replaces_climate_rows(self):
        manifest_path = self.root / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=["ruta", "modalidad", "split", "ground_truth"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "ruta": "data/vision/train/Forest.jpg",
                    "modalidad": "imagen",
                    "split": "train",
                    "ground_truth": "Forest",
                }
            )
            writer.writerow(
                {
                    "ruta": "old-date",
                    "modalidad": "serie_temporal",
                    "split": "train",
                    "ground_truth": "fire",
                }
            )
        climate = pd.DataFrame(
            {
                "fecha": pd.to_datetime(["2012-06-01"]),
                "region": ["Bejaia"],
                "etiqueta": [1],
                "clase_str": ["fire"],
                "particion": ["train"],
            }
        )
        rutas = {("train", "Bejaia"): "data/sequences/clima_bejaia_train.csv"}

        rows = generar_manifest_clima(climate, rutas, manifest_path)
        generar_manifest_clima(climate, rutas, manifest_path)
        with manifest_path.open(encoding="utf-8", newline="") as source:
            merged = list(csv.DictReader(source))

        self.assertEqual(len(rows), 1)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["modalidad"], "imagen")
        self.assertEqual(merged[1]["ruta"], rutas[("train", "Bejaia")])
        self.assertEqual(merged[1]["fecha_objetivo"], "2012-06-01")
        self.assertEqual(merged[1]["region"], "Bejaia")
        self.assertEqual(merged[1]["ground_truth"], "fire")

    def test_saves_one_existing_csv_shard_per_region_and_split(self):
        windows = {}
        for split in ("train", "val", "test"):
            windows[split] = {
                "X": np.ones((2, 30, 4), dtype=np.float32),
                "y": np.array([0, 1], dtype=np.int64),
                "fechas": np.array(
                    [pd.Timestamp("2012-06-01"), pd.Timestamp("2012-06-02")]
                ),
                "regiones": np.array(["Bejaia", "Sidi_Bel_Abbes"]),
            }

        routes = guardar_ventanas_csv(windows, self.root)

        self.assertEqual(len(routes), 6)
        for route in routes.values():
            self.assertTrue((self.root / route).is_file())
        filenames_by_split = {
            split: {
                Path(path).name
                for (particion, _), path in routes.items()
                if particion == split
            }
            for split in ("train", "val", "test")
        }
        self.assertFalse(filenames_by_split["train"] & filenames_by_split["val"])
        self.assertFalse(filenames_by_split["train"] & filenames_by_split["test"])
        self.assertFalse(filenames_by_split["val"] & filenames_by_split["test"])
        sample = pd.read_csv(self.root / routes[("train", "Bejaia")])
        self.assertEqual(sample.loc[0, "temp_lag_30"], 1.0)
        self.assertEqual(sample.loc[0, "lluvia_lag_01"], 1.0)


if __name__ == "__main__":
    unittest.main()

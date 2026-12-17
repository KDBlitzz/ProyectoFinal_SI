"""Comprueba la evaluación en prueba de RNN, Bi-LSTM y GRU (UD9, Hito 3)."""

import csv
import json
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
SEQ = RAIZ / "experiments" / "sequences"


class TestUD9Hito3(unittest.TestCase):
    def test_reconstruccion_verificada(self):
        registro = json.loads((SEQ / "ud9_reproduccion.json").read_text(encoding="utf-8"))
        self.assertTrue(registro["comprobaciones"])
        self.assertTrue(all(c["ok"] for c in registro["comprobaciones"]))

    def test_umbral_de_prueba_es_el_de_validacion(self):
        for tipo in ("rnn", "bilstm", "gru"):
            historial = json.loads((SEQ / f"secuencial_{tipo}.json").read_text(encoding="utf-8"))
            prueba = json.loads((SEQ / f"secuencial_{tipo}_test.json").read_text(encoding="utf-8"))
            self.assertEqual(prueba["umbral"], historial["config"]["umbral_optimo_val"])
            self.assertEqual(prueba["n_muestras"], 36)
            matriz = prueba["matriz_confusion"]
            self.assertEqual(sum(matriz.values()), 36)
            self.assertEqual(matriz["tp"] + matriz["fn"], prueba["n_positivos"])

    def test_tabla_con_prueba_de_las_tres(self):
        with (SEQ / "tabla_ablacion_secuencial.csv").open(encoding="utf-8") as fuente:
            filas = {fila["modelo"]: fila for fila in csv.DictReader(fuente)}
        self.assertEqual(set(filas), {"RNN", "BILSTM", "GRU"})
        for fila in filas.values():
            self.assertTrue(fila["f1_test"].strip())
            self.assertTrue(fila["auc_test"].strip())

    def test_modelo_seleccionado_sigue_siendo_gru(self):
        metadata = json.loads((RAIZ / "models" / "mejor_secuencial.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["arquitectura"]["tipo"], "gru")
        self.assertEqual(metadata["umbral_optimo"], 0.48)


if __name__ == "__main__":
    unittest.main()

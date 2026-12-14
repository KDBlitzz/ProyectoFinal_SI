import csv
import json
import tempfile
import unittest
from pathlib import Path

from backend.ablation import ABLATION_COLUMNS, merge_rows, read_ablation, write_ablation
from backend.pipeline import (
    VULNERABILIDAD_POR_CLASE,
    RNAPBackendService,
    emparejar_escenarios,
    indice_combinado,
    semaforo,
    vulnerabilidad,
)
from backend.config import CLASS_NAMES


class FusionTests(unittest.TestCase):
    def test_indice_con_pesos_de_la_plantilla(self):
        self.assertAlmostEqual(indice_combinado(1.0, 1.0), 1.0)
        self.assertAlmostEqual(indice_combinado(1.0, 0.0), 0.55)
        self.assertAlmostEqual(indice_combinado(0.0, 1.0), 0.45)

    def test_pesos_y_rangos_invalidos(self):
        with self.assertRaises(ValueError):
            indice_combinado(0.5, 0.5, 0.7, 0.7)
        with self.assertRaises(ValueError):
            indice_combinado(1.2, 0.5)

    def test_semaforo_y_alerta_en_el_umbral(self):
        self.assertEqual(semaforo(0.75), "rojo")
        self.assertEqual(semaforo(0.7499), "amarillo")
        self.assertEqual(semaforo(0.50), "amarillo")
        self.assertEqual(semaforo(0.49), "verde")

    def test_vulnerabilidad_agua_nula_y_bosque_alta(self):
        self.assertEqual(vulnerabilidad("SeaLake"), 0.0)
        self.assertEqual(vulnerabilidad("River"), 0.0)
        self.assertEqual(vulnerabilidad("Forest"), 1.0)
        self.assertEqual(set(VULNERABILIDAD_POR_CLASE), set(CLASS_NAMES))

    def test_emparejamiento_determinista_y_equilibrado(self):
        a = emparejar_escenarios(50, 24, seed=42)
        self.assertEqual(a, emparejar_escenarios(50, 24, seed=42))
        self.assertNotEqual(a, emparejar_escenarios(50, 24, seed=7))
        self.assertEqual(sorted(a[:24]), list(range(24)))
        self.assertEqual(len(a), 50)


class ServicioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.servicio = RNAPBackendService()

    def test_dto_tiene_una_llave_por_unidad_y_es_json(self):
        fila = self.servicio.listar_imagenes("val")[0]
        dto = self.servicio.analizar(self.servicio.cargar_imagen(fila["ruta"]), 0)
        for llave in ("ud6_cnn", "ud7_transfer_lora", "ud8_latent_vae", "ud9_sequences", "fusion_tardia"):
            self.assertIn(llave, dto)
        json.dumps(dto)

    def test_escenarios_reproducibles_y_cubren_el_split(self):
        a = self.servicio.escenarios_emparejados("val")
        b = self.servicio.escenarios_emparejados("val")
        self.assertEqual(a["pares"], b["pares"])
        self.assertEqual(a["n_pares"], len(self.servicio.listar_imagenes("val")))
        self.assertEqual(sum(a["semaforo"].values()), a["n_pares"])

    def test_rechaza_rutas_fuera_del_proyecto(self):
        with self.assertRaises(ValueError):
            self.servicio.cargar_imagen("../../etc/passwd")

    def test_split_invalido(self):
        with self.assertRaises(ValueError):
            self.servicio.listar_imagenes("todo")


class AblacionTests(unittest.TestCase):
    def test_lectura_escritura_y_duplicados(self):
        fila = dict(zip(ABLATION_COLUMNS, ["UD6", "cnn", 1000, 100.0, 12.5, "F1_macro", 0.5]))
        nueva = {**fila, "Metrica_Test_Valor": 0.7}
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "ablation_summary.csv"
            write_ablation(merge_rows([fila, nueva]), ruta)
            filas = read_ablation(ruta)
        self.assertEqual(len(filas), 1)
        self.assertEqual(filas[0]["Metrica_Test_Valor"], 0.7)

    def test_columna_faltante(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "a.csv"
            with ruta.open("w", newline="") as f:
                csv.writer(f).writerow(["Unidad", "Modelo"])
            with self.assertRaises(ValueError):
                read_ablation(ruta)


if __name__ == "__main__":
    unittest.main()


class AdaptadoresTests(unittest.TestCase):
    def test_ud7_sin_checkpoints_es_stub_y_respeta_el_contrato(self):
        from PIL import Image

        from backend.adaptadores import UD7Adapter

        with tempfile.TemporaryDirectory() as tmp:
            ud7 = UD7Adapter(raiz_modelos=tmp)
        self.assertEqual(ud7.modo, "stub")
        salida = ud7.predict(Image.new("RGB", (64, 64), (10, 120, 30)))
        for llave in ("modelo", "clase", "confianza", "probabilidades"):
            self.assertIn(llave, salida)
        with self.assertRaises(ValueError):
            ud7.predict(Image.new("RGB", (64, 64)), modelo="otro")

    def test_ud8_carga_los_modelos_reales_de_flores(self):
        from backend.adaptadores import cargar_ud8

        ud8 = cargar_ud8()
        self.assertEqual(ud8.modo, "real")
        self.assertEqual(set(ud8.models), {"dae", "vae"})

    def test_pipeline_usa_ud8_real_y_ud9_con_ventanas_reales(self):
        servicio = RNAPBackendService()
        self.assertEqual(servicio.estado()["modos"]["ud8_latent_vae"], "real")
        ventanas = servicio.ventanas_climaticas()
        self.assertEqual(ventanas["X"].shape[1:], (30, 4))
        self.assertIsNotNone(servicio.espacio_latente())


class ConsolidacionTests(unittest.TestCase):
    def _escribir(self, ruta: Path, texto: str) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(texto, encoding="utf-8")

    def test_junta_las_cuatro_partes_y_convierte_la_tabla_de_ud9(self):
        from backend.ablation import collect_part_rows

        cabecera = ",".join(ABLATION_COLUMNS) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            self._escribir(raiz / "ud6_ablation.csv", cabecera + "UD6,cnn,100,100,5,F1_macro,0.9\n")
            self._escribir(raiz / "ud7_ablation.csv", cabecera + "UD7,lora,10,1.5,9,F1_macro,0.95\n")
            self._escribir(raiz / "ud8_ablation.csv", cabecera + "UD8,dae,50,100,7,PSNR,22.5\n")
            self._escribir(
                raiz / "sequences" / "tabla_ablacion_secuencial.csv",
                "modelo,parametros,tiempo_s,f1_test,auc_test\nGRU,5000,3.5,0.71,\nRNN,4000,2.0,0.66,0.8\n",
            )
            filas, estado = collect_part_rows(raiz)  # sin ud9_ablation.csv: usa la tabla de la Parte 4
        self.assertNotIn("FALTA", estado.values())
        ud9 = [f for f in filas if f["Unidad"] == "UD9"]
        self.assertEqual(len(ud9), 3)  # el AUC vacio de GRU se omite
        self.assertEqual({f["Metrica_Test_Nombre"] for f in ud9}, {"F1", "AUC"})

    def test_avisa_cuando_falta_una_parte(self):
        from backend.ablation import collect_part_rows

        with tempfile.TemporaryDirectory() as tmp:
            filas, estado = collect_part_rows(Path(tmp))
        self.assertEqual(filas, [])
        self.assertEqual(set(estado.values()), {"FALTA"})

    def test_ud9_prefiere_su_csv_directo(self):
        from backend.ablation import collect_part_rows

        cabecera = ",".join(ABLATION_COLUMNS) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            self._escribir(raiz / "ud9_ablation.csv", cabecera + "UD9,GRU,3681,100,3.008,F1,0.5185\n")
            self._escribir(
                raiz / "sequences" / "tabla_ablacion_secuencial.csv",
                "modelo,parametros,tiempo_s,f1_test,auc_test\nGRU,1,1,0.1,0.1\n",
            )
            filas, estado = collect_part_rows(raiz)
        self.assertEqual(len(filas), 1)
        self.assertEqual(filas[0]["Metrica_Test_Valor"], 0.5185)
        self.assertTrue(estado["UD9"].startswith("ud9_ablation.csv"))


class ValidacionProvisionalTests(unittest.TestCase):
    def test_las_filas_de_validacion_llevan_sufijo_y_cubren_las_cuatro_unidades(self):
        from backend.ablation import collect_validation_rows
        from backend.config import EXPERIMENTS_ROOT

        filas, estado = collect_validation_rows(EXPERIMENTS_ROOT)
        if "FALTA" in estado.values():
            self.skipTest(f"faltan tablas de validacion: {estado}")
        self.assertEqual({f["Unidad"] for f in filas}, {"UD6", "UD7", "UD8", "UD9"})
        self.assertTrue(all(f["Metrica_Test_Nombre"].endswith("_val") for f in filas))

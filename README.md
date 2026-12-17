# Proyecto Final - Equipo 2
 
## Datos de vision (Hito 1)
 
Prepara un subconjunto balanceado de EuroSAT RGB, dividido por clase en
60 % entrenamiento, 20 % validacion y 20 % prueba. La semilla es 42 y el tamano
es fijo: **300 imagenes por clase en cualquier maquina** (180 train, 60 val y
60 test por clase; 3 000 imagenes en total). El numero esta en el codigo
(`SAMPLES_PER_CLASS` en `data\get_data.py`) y no depende de si hay GPU.
 
Desde la raiz del repositorio:
 
```powershell
python data\get_data.py
```
 
Para usar un archivo ya descargado:
 
```powershell
python data\get_data.py --archive C:\ruta\EuroSAT_RGB.zip
```
 
`data\manifest.csv` es el contrato del equipo: todos entrenan y evaluan con las
imagenes que lista. Por eso, si el manifiesto ya tiene una particion y se pide
otra distinta (otro tamano u otra semilla), `get_data.py` se detiene sin cambiar
nada. Volver a correrlo con los mismos valores es seguro: deja todo igual.
Reemplazar la particion requiere acuerdo del equipo y la opcion explicita:
 
```powershell
python data\get_data.py --rehacer-particion
```
 
El archivo de origen se descarga de Zenodo (EuroSAT RGB, licencia MIT) y se
guarda en la cache del usuario, no en el repositorio. Las imagenes seleccionadas
se guardan en `data\vision\images\<split>\<clase>\`; `data\manifest.csv`
registra su ruta, split, tamano, fuente, licencia y etiqueta. Si ya hay filas de
series temporales en el manifiesto, se conservan.
 
Ejecuta las pruebas de preparacion de datos con:
 
```powershell
python -m unittest discover -s data\tests
```
 
### Carga compartida (Partes 1, 2 y 3)
 
Los tres splits se cargan desde el mismo `manifest.csv`; las etiquetas usan
indices estables en `CLASS_NAMES`. La carga no depende de `torchvision`.
 
```python
from data.datasets import (
    BATCH_SIZE,
    build_eurosat_dataloaders,
    imagenet_normalization,
)
 
# Para CNN/transfer: resize a 128, aumento solo en train, sin normalizar.
loaders = build_eurosat_dataloaders(batch_size=BATCH_SIZE)
train_loader = loaders["train"]
val_loader = loaders["val"]
test_loader = loaders["test"]  # no shuffle ni aumento
 
# Para un backbone preentrenado en ImageNet:
transfer_loaders = build_eurosat_dataloaders(
    image_size=224,
    normalization=imagenet_normalization(),
)
 
# Para DAE/VAE: mantener las imagenes originales de 64x64.
ae_loaders = build_eurosat_dataloaders(image_size=None)
```
 
Cada lote devuelve `(imagenes, etiquetas)`, con imagenes RGB `float32` en
`[0, 1]` y etiquetas `torch.long`. Para usar los datos limpios al entrenar un
autoencoder, desactiva el aumento con `augment_train=False`; las corrupciones
se aplican despues al tensor de entrada y se comparan contra la imagen limpia.
La prueba queda sin aumento y no debe usarse para escoger modelos ni parametros.
 
La configuracion comun esta en `backend\config.py`: `SEED`, `DEVICE`,
`NUM_WORKERS=0`, rutas y nombres de clase. El mismo `manifest.csv` debe
conservarse al agregar las filas de las series climaticas.
 
`requirements.txt` incluye las dependencias base de la aplicacion y de las
partes de vision, secuencias y tablero. Si una parte agrega otra libreria,
actualiza ese archivo junto con su codigo.
 
## Transfer learning y LoRA (Parte 2)

UD7 adapta un ViT-B/16 de `timm` (`vit_base_patch16_224.augreg2_in21k_ft_in1k`) a EuroSAT con
Full Fine-Tuning y con LoRA. El servicio esta en `backend/services/ud7_transfer_lora.py` y el
orquestador lo usa a traves de `UD7Adapter` (`backend/adaptadores.py`).

```powershell
python models\descargar_modelos.py               # baja el checkpoint del Full FT (327 MB) y verifica su SHA-256
python experiments\ud7_h1_auditoria.py           # verificacion del Hito 1 (capas, parametros, LoRA)
python experiments\ud7_evaluar_test.py --confirmar   # evaluacion unica en prueba (Hito 3)
```

El entrenamiento corre en Colab con GPU T4: `experiments/ud7_entrenamiento_h2.ipynb`.

**Checkpoints.** `models/ud7_vit_lora_r8.pt` (adaptadores y cabeza, 2.9 MB) esta en el
repositorio. `models/ud7_vit_full_ft.pt` (327 MB) no cabe en GitHub: su enlace, tamano y SHA-256
estan en `models/manifest_models.json`, y `models/descargar_modelos.py` lo descarga y lo verifica.
El archivo esta en `.gitignore` para que no se suba por error. Sin el Full FT, `UD7Adapter` sigue en
modo real con LoRA, que es el modelo seleccionado en `models/ud7_seleccion.json`.

## Series climaticas y riesgo de incendio (Parte 4)
 
Desde la raiz del repositorio, prepara primero las series diarias y sus filas
en el manifiesto compartido:
 
```bash
# Solo la primera vez, si aun no tienes el entorno del proyecto:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
 
python -m data.datos_clima
```
 
El pipeline descarga Algerian Forest Fires (UCI 547) y el clima diario de
Open-Meteo para Bejaia y Sidi-Bel Abbes. Usa temperatura maxima, humedad media,
viento maximo y lluvia; obtiene las etiquetas de incendios del CSV UCI. Por
defecto descarga clima desde mayo de 2012 para disponer de los 30 dias previos
a la primera etiqueta. Para el Hito 2, el split es cronologico y se aproxima a
70/15/15 con cortes por fecha: train hasta el 25 de agosto, validacion del 26
de agosto al 12 de septiembre y prueba del 13 al 30 de septiembre. Cada region
tiene 86/18/18 ejemplos (172/36/36 entre ambas), aproximadamente 70.5/14.8/14.8;
la diferencia respecto a 70/15/15 se debe a que las fechas son indivisibles.
Las entradas son los 30 dias anteriores a la fecha etiquetada, y el escalador
se ajusta solo con train; asi se preserva el orden temporal y no se mezclan
fechas futuras con entrenamiento.
 
El comando genera seis CSV versionables en `data/sequences/`, uno por region y
split. En el manifiesto, `ruta` apunta al CSV existente y `fecha_objetivo`
identifica la muestra dentro de ese archivo. Tambien genera el conteo requerido
para el Hito 1 en `experiments/sequences/balance_clases_clima.csv`. Los CSV de
origen descargados se mantienen locales y no se versionan.
 
Para ejecutar la comparacion RNN/Bi-LSTM/GRU, auditoria geografica y
exportacion de resultados:
 
```bash
python -m backend.services.secuencias
```
 
Las tres arquitecturas se comparan con metricas de validacion; el umbral y la
arquitectura ganadora se seleccionan sin consultar prueba. La particion de
prueba se evalua para el modelo seleccionado.

En el Hito 3 se miden tambien RNN y Bi-LSTM en prueba, sin volver a elegir
umbrales ni modelo:

```bash
python experiments/ud9_evaluar_test.py --confirmar
```

El script reconstruye los tres modelos con la semilla 42 y solo evalua si el
historial de las 60 epocas, los umbrales de validacion y los pesos de la GRU
coinciden con los guardados (`experiments/sequences/ud9_reproduccion.json`).
Deja `secuencial_{rnn,bilstm}_test.json`, completa las columnas de prueba de
`tabla_ablacion_secuencial.csv` y genera `ud9_test_confusion.png`,
`ud9_test_fallos.png` y `ud9_auditoria.png` en `experiments/figures/`. La auditoria regional es un
analisis separado y reporta explicitamente cada escenario de transferencia.

Los pesos y metadatos quedan en `models/`; historiales, metricas, auditoria,
`serie_prueba.csv` y analisis de errores quedan en `experiments/sequences/`.
`backend.services.ud9_sequences.UD9Service` entrega las ventanas reales de
prueba al backend. Hasta que existan pesos exportados, reporta modo `stub`;
cuando se entrena y exporta un modelo, carga sus pesos y aplica el escalador
guardado para inferencia. El actualizador del manifiesto conserva las filas de
EuroSAT y reemplaza unicamente las filas temporales anteriores.
 
La particion mantiene el orden temporal y aproxima la proporcion 70/15/15
requerida para el Hito 2. Antes de reportar metricas, comprueba los conteos de
etiquetas; el AUC no se define si una particion contiene una sola clase.
 
## Orquestador, tablero y entrega (Parte 5)
 
```powershell
pip install -r requirements.txt
streamlit run frontend\app_streamlit.py      # tablero de 4 pestanas
python -m unittest discover -s backend\tests -t .
python experiments\consolidar_ablacion.py    # consolida ablation_summary.csv y dibuja la figura
python auditor.py --hito 1                   # revisa las 3 capas, el manifest y /data
python auditor.py --hito 1 --zip entrega_h1.zip
```
 
**Capas.** El tablero (`frontend/app_streamlit.py`) solo importa `backend.pipeline`;
`RNAPBackendService` es el unico que llama a los servicios `ud6_cnn`, `ud7_transfer_lora`,
`ud8_latent_vae` y `ud9_sequences`. El auditor falla si `/backend` importa streamlit o gradio,
o si `/frontend` contiene `torch.load(`, `.fit(` o `loss.backward()`.
 
**Stubs.** Mientras una parte no entregue su modelo, su servicio corre en `modo = "stub"` y el
tablero muestra un aviso. Cada parte reemplaza el cuerpo de su servicio manteniendo las firmas
documentadas en el encabezado del archivo, y pone `self.modo = "real"`. Los valores de un
stub no son resultados y no van a `ablation_summary.csv` ni al Manual.
 
**Fusion tardia.** `score = 0.55 * vulnerabilidad + 0.45 * riesgo_climatico`; alerta si
`score >= 0.75`; semaforo verde (< 0.50), amarillo (0.50-0.75) o rojo. La vulnerabilidad sale de
la clase que predice el mejor modelo de vision (`VULNERABILIDAD_POR_CLASE` en `pipeline.py`).
Los pesos, los umbrales y la tabla de vulnerabilidad son propuestas iniciales y se ajustan en
validacion. Los escenarios emparejados barajan las ventanas climaticas con `SEED = 42` y las
asignan en ciclo; por defecto usan validacion, y la prueba solo se usa una vez, al final.
 
**Servicio de la Parte 4.** `ventanas_prueba()` debe devolver las ventanas reales de la
particion de prueba; las del stub son sinteticas y solo sirven para la interfaz.

### Pestana Estadisticas

Muestra la tabla consolidada, las tablas de cada unidad (UD6 a UD9), las figuras de
prueba, las curvas de entrenamiento y el conteo verde/amarillo/rojo de la fusion en los
escenarios emparejados de prueba (pesos y umbrales fijos, semilla 42).

Para regenerar la tabla y la figura con datos de prueba (sin `--provisional-validacion`):

```powershell
python experiments\consolidar_ablacion.py
python auditor.py --hito 3
```

## Video de respaldo

PENDIENTE: pegar aqui el enlace (2 a 3 minutos, sin cortes).

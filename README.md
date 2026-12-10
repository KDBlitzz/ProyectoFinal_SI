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
a la primera etiqueta, entrena con fechas anteriores a agosto, valida agosto y
reserva septiembre para prueba. Las entradas son los 30 dias anteriores a la
fecha etiquetada, y el escalador se ajusta solo con train.

Para ejecutar la comparacion RNN/Bi-LSTM/GRU, auditoria geografica y
exportacion de resultados:

```bash
python -m backend.services.secuencias
```

Los pesos y metadatos quedan en `models/`; historiales, metricas, auditoria,
`serie_prueba.csv` y analisis de errores quedan en `experiments/sequences/`.
El modulo `backend.services.secuencias` expone `cargar_modelo_secuencial` y
`predecir_riesgo` para integrar despues con el tablero. Cada fila climatica en
`data/manifest.csv` usa `modalidad=serie_temporal`, `split`, etiqueta y
region; `ruta` contiene la fecha objetivo. El actualizador conserva las filas
de EuroSAT y reemplaza unicamente las filas temporales anteriores.

La particion temporal supone que el equipo acepta junio-julio/ agosto/
septiembre como train/validacion/prueba y la ventana estricta anterior al dia
objetivo. Antes de reportar las metricas, comprueba los conteos de etiquetas:
septiembre puede tener muy pocos incendios y el AUC no se define si una
particion contiene una sola clase.

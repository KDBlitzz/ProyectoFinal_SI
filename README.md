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

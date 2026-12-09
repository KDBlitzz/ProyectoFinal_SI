# Proyecto Final - Equipo 2

## Datos de vision (Hito 1)

Prepara un subconjunto balanceado de EuroSAT RGB, dividido por clase en
60 % entrenamiento, 20 % validacion y 20 % prueba. La semilla por defecto es
42. En equipos con CUDA selecciona 300 imagenes por clase; en CPU, 120.

Desde la raiz del repositorio:

```powershell
python data\get_data.py
```

Para fijar el tamano independientemente del hardware o usar un archivo ya
descargado:

```powershell
python data\get_data.py --samples-per-class 120 --seed 42
python data\get_data.py --archive C:\ruta\EuroSAT_RGB.zip --samples-per-class 120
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

# UD8 · Entrenamiento y evaluación

La corrupción y la evidencia del Hito 1 están en [UD8 · Hito 1](ud8_hito1.md).

## Diseño del experimento

Los dos autoencoders reciben el mismo lote de parches corrompidos de 64 × 64 y reconstruyen los parches originales. Usan el manifiesto del equipo, tandas de 32, semilla 42, Adam con tasa de 0.001 y 15 épocas. Los parámetros de corrupción son σ = 0.10 para el ruido y 0.30 para la opacidad de las nubes. La corrupción de entrenamiento cambia entre épocas y se replica para el DAE y el VAE. La de validación se mantiene fija.

Tres convoluciones reducen cada parche de 64 × 64 a mapas de 8 × 8. El DAE los convierte en un vector de 64 componentes. El VAE estima una media y una varianza para cada componente, muestrea durante el entrenamiento y usa la media en evaluación. Los dos decodificadores reconstruyen un parche RGB con valores entre 0 y 1. El DAE minimiza MSE y el VAE añade divergencia KL promediada por dimensión con peso 0.001. Para ambos se conserva el checkpoint de menor MSE de validación.

## Reproducción

Desde la raíz del repositorio, ejecuta `python -m experiments.ud8_train`. El script guarda los dos checkpoints y sus metadatos de arquitectura en `models/`. En `experiments/` quedan las curvas, los historiales por época, la comparación de validación global y por clase, y los parches con mayor MSE de cada modelo. La proyección t-SNE usa los vectores latentes de los 600 parches de validación corrompidos y colorea los puntos según la clase de EuroSAT.

Para el Hito 3, una vez cerrados los modelos, `python -m experiments.ud8_train --evaluate-test` evalúa los checkpoints existentes en la prueba sellada y exporta `ud8_test.json`, los casos de mayor error y `ud8_ablation.csv`. La Parte 5 puede incorporar esas filas a la tabla consolidada. La línea base es el parche corrompido sin reconstrucción. MSE y PSNR se calculan por parche en la escala de píxeles `[0, 1]` y después se promedian. El PSNR se limita a 120 dB en reconstrucciones exactas.

## Resultados en validación

| Reconstrucción | MSE medio | PSNR medio (dB) |
| --- | ---: | ---: |
| Parche corrompido | 0.01204 | 19.22 |
| DAE | 0.00580 | 24.69 |
| VAE | 0.00691 | 23.86 |

Los dos modelos mejoraron el promedio de validación y el DAE obtuvo el menor error. `Industrial` tuvo el MSE medio más alto en ambos modelos. En el parche de mayor error, los dos suavizaron los bordes de los techos y elevaron el MSE respecto al parche corrompido. El caso se puede inspeccionar en la [figura de fallos](../experiments/figures/ud8_val_fallos.png).

En la [proyección t-SNE](../experiments/figures/ud8_tsne.png) se observa solapamiento entre varias clases. `Forest` y `SeaLake` tienden a concentrarse en una región compartida en ambas proyecciones. El t-SNE es exploratorio y el objetivo de entrenamiento fue reconstrucción.

## Integración con el orquestador

`UD8Service()` respeta el contrato de demostración de `Parte_5`. Al construir el orquestador, se pueden inyectar los dos modelos cargados y el archivo de puntos t-SNE. Las rutas salen de `backend.config`.

```python
import json

import torch

from backend.config import EXPERIMENTS_ROOT, MODELS_ROOT
from backend.services.ud8_latent_vae import AUTOENCODERS, UD8Service

models = {}
for name, model_class in AUTOENCODERS.items():
    path = MODELS_ROOT / f"ud8_{name}.pt"
    architecture = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    model = model_class(latent_dim=architecture["latent_dim"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    models[name] = model

ud8 = UD8Service(**models, latent_path=EXPERIMENTS_ROOT / "ud8_latent_vae.json")
```

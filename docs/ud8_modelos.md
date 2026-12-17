# UD8. Entrenamiento y evaluación de reconstrucción

Carlos Flores · Parte 3

La corrupción y la evidencia del Hito 1 están en [UD8 · Hito 1](ud8_hito1.md).

## Demostración y artefactos

En el tablero, abre **Reconstrucción DAE/VAE**, elige un parche de validación y ajusta el ruido y el nivel de nubes. La pestaña muestra el original, la entrada degradada, las reconstrucciones de ambos modelos y sus métricas. Para reproducir la configuración evaluada, usa ruido 0.10 y nubes 0.30.

- [Reconstrucciones de cuatro clases](../experiments/figures/ud8_reconstrucciones_h2.png). Cada fila muestra el primer parche de validación de su clase en el manifiesto.
- [Curvas de entrenamiento y validación](../experiments/figures/ud8_curvas.png).
- [Tabla descargable de validación](../experiments/ud8_tabla_h2_validacion.csv) y [métricas por clase](../experiments/ud8_val.json).

Regenera la figura y la tabla con los checkpoints existentes mediante `python -m experiments.ud8_train --evaluate-validation`.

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

## Interpretación del espacio latente

La [proyección t-SNE](../experiments/figures/ud8_tsne.png) representa en dos dimensiones los códigos de 64 componentes de los 600 parches degradados de validación. En ambos modelos, muchos parches de `Forest` y `SeaLake` ocupan una región común. Las muestras de `Residential`, `Highway` y `Industrial` se mezclan con varias otras clases. Este patrón sugiere que los códigos conservan rasgos visuales útiles para reconstruir, como el color y la textura, que pueden coincidir en terrenos de distintas clases. Los modelos se entrenaron para reconstruir cada recorte. El gráfico describe vecindades locales y la separación que se observa es cualitativa.

## Resultados en prueba del Hito 3

Se realizó una sola pasada de evaluación de los dos checkpoints seleccionados en validación. Se usaron los 600 parches de prueba de EuroSAT, en lotes de 32 y con la misma corrupción para ambos modelos. Esa corrupción combinó ruido gaussiano de desviación estándar 0.10 y nivel de nubes 0.30, con semilla base de prueba 3000042.

| Reconstrucción | MSE medio | PSNR medio (dB) |
| --- | ---: | ---: |
| Parche corrompido | 0.01208 | 19.21 |
| DAE | 0.00583 | 24.64 |
| VAE | 0.00704 | 23.70 |

El DAE obtuvo el menor MSE y el mayor PSNR medio en prueba. Ganó 5.43 dB sobre la entrada corrompida y el VAE ganó 4.49 dB. Ambos tuvieron su mayor MSE medio por clase en `Industrial` (0.01940 para DAE y 0.02251 para VAE). En los dos casos de mayor error, las reconstrucciones suavizan los bordes de los techos y llegan a un MSE mayor que el de sus respectivas entradas corrompidas.

Los resultados están en [la tabla para consolidación](../experiments/ud8_ablation.csv), el [detalle por clase](../experiments/ud8_test.json) y la [figura de fallos de prueba](../experiments/figures/ud8_test_fallos.png).

## Integración con el orquestador

`RNAPBackendService` llama a `cargar_ud8()` para cargar el DAE y el VAE desde `models/` e inyectarlos en `UD8Service`. Cada checkpoint `.pt` tiene un JSON con los parámetros de arquitectura. El servicio usa el modo `real` cuando dispone de ambos modelos y entrega al tablero las reconstrucciones y la proyección t-SNE. El Hito 2 usa el conjunto de validación de 600 parches para las cifras reportadas.

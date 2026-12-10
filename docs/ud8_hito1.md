# UD8 · Autoencoders y espacio latente

Carlos Flores · Parte 3 · Hito 1

La Parte 3 usa los parches RGB de EuroSAT de 64 × 64 y el manifiesto de la Parte 1. El subconjunto contiene 300 imágenes por clase, repartidas en 180 para entrenamiento, 60 para validación y 60 para prueba. El cargador conserva los valores de píxel en `[0, 1]` y desactiva el aumento de datos para usar el parche original como objetivo de reconstrucción.

En la capa de lógica, `corrupt_images` añade ruido gaussiano por píxel y canal. Las nubes simulan manchas blancas suaves mediante una cuadrícula aleatoria redimensionada y mezclada con los tres canales. La semilla compartida es 42. Con la misma semilla y el mismo orden de imágenes se obtiene la misma corrupción.

La figura usa cuatro parches reales de validación. Cada fila muestra el original, ruido con desviación estándar de 0.10, nube con nivel de opacidad 0.30 y la combinación de ambos. El parámetro de opacidad modula la intensidad del blanqueamiento y no mide el porcentaje de superficie cubierta.

![Parches de EuroSAT originales y corrompidos](../experiments/figures/ud8_hito1_corrupcion.png)

Para regenerar la figura desde la raíz del repositorio, ejecuta `python -m experiments.ud8_hito1`.

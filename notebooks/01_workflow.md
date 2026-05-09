# Workflow de aprendizaje

## 1. Entender el dato

Cada ejemplo de entrenamiento es un cubo raster con forma:

```text
canales x alto x ancho = 7 x 128 x 128
```

Canales:

1. elevacion normalizada
2. pendiente
3. edificios
4. calles
5. impermeabilidad
6. capacidad de alcantarillado
7. lluvia

La etiqueta es un raster `1 x 128 x 128` con probabilidad de inundacion.

## 2. Por que U-Net

U-Net funciona bien cuando la salida es un mapa pixel a pixel. En este proyecto cada pixel necesita una prediccion, no una sola clase para toda la ciudad.

## 3. Como pasar a datos reales

En ArcGIS Pro:

1. reproyecta todas las capas a un CRS metrico local,
2. define una resolucion comun, por ejemplo 1 m o 2 m,
3. rasteriza edificios, calles y alcantarillado,
4. calcula pendiente desde el DEM,
5. crea tiles de entrenamiento,
6. guarda cada tile como matriz multibanda o como rasters alineados.

## 4. Que mejorar despues

- Sustituir etiquetas sinteticas por manchas de inundacion historicas.
- Anadir distancia al rio/costa y curvatura del terreno.
- Anadir lluvia temporal y usar ConvLSTM o U-Net 3D.
- Validar por barrios completos, no solo por tiles aleatorios.
- Comparar contra un modelo fisico como baseline.

# Roadmap para datos reales

## Version 1: susceptibilidad estatica

Entrada:

- DEM
- pendiente
- edificios rasterizados
- calles rasterizadas
- impermeabilidad
- capacidad de alcantarillado estimada
- escenario de lluvia constante

Salida:

- probabilidad de inundacion por pixel

Etiquetas recomendadas:

- manchas historicas de inundacion,
- mapas de emergencia,
- simulaciones hidraulicas exportadas a raster.

## Version 2: profundidad aproximada

Cambiar la etiqueta de probabilidad a profundidad en metros. La perdida puede combinar `L1Loss` o `MSELoss` con penalizaciones en zonas secas.

## Version 3: lluvia temporal

Entrada con varios pasos de lluvia:

```text
tiempo x canales x alto x ancho
```

Arquitecturas candidatas:

- ConvLSTM U-Net
- U-Net 3D
- Transformer espacial-temporal, solo cuando haya muchos datos

## Version 4: integracion ArcGIS mas completa

- script de preprocesado con `arcpy`,
- exportacion de tiles desde un proyecto ArcGIS Pro,
- raster function personalizada,
- paquete `.dlpk` versionado.

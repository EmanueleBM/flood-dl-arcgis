# FloodDL-ArcGIS

Proyecto didactico en Python para aprender deep learning aplicado a inundaciones urbanas y preparar salidas que se puedan usar en ArcGIS.

La idea inicial es entrenar una red tipo U-Net que predice probabilidad o profundidad relativa de inundacion por pixel a partir de capas raster:

- elevacion o DEM
- pendiente
- edificios
- calles
- impermeabilidad
- capacidad de alcantarillado
- lluvia de diseno

Este repositorio empieza con datos sinteticos para aprender sin depender de licencias ni descargas pesadas. Despues puedes reemplazarlos por capas reales exportadas desde ArcGIS Pro.

## Que problema resuelve

No es un simulador hidraulico fisico completo como HEC-RAS, Iber o SWMM. Es un modelo de deep learning/surrogate model: aprende patrones espaciales que aproximan donde se acumularia el agua. Para una version profesional conviene combinarlo con simulaciones hidraulicas reales o historicos de inundacion.

El objetivo educativo es:

1. generar o preparar capas geoespaciales,
2. entrenar un modelo de segmentacion raster,
3. inferir un mapa de inundacion,
4. exportar GeoTIFF y metadatos compatibles con flujos de ArcGIS,
5. dejar el proyecto presentable en GitHub.

## Estructura

```text
.
├── arcgis/
│   └── flood_unet.emd.template.json
├── notebooks/
│   └── 01_workflow.md
├── scripts/
│   ├── generate_synthetic_dataset.py
│   ├── train_unet.py
│   ├── predict_tile.py
│   └── export_emd.py
├── src/
│   └── flood_dl_arcgis/
│       ├── data.py
│       ├── infer.py
│       ├── model.py
│       ├── synthetic.py
│       └── train.py
├── tests/
│   └── test_synthetic.py
├── pyproject.toml
└── requirements.txt
```

## Instalacion

Recomendado con conda o mamba:

```powershell
conda create -n flooddl python=3.11 -y
conda activate flooddl
pip install -r requirements.txt
pip install -e .
```

Si trabajas dentro del Python de ArcGIS Pro, instala las dependencias con cuidado porque ArcGIS tiene su propio entorno. Para entrenamiento pesado suele ser mas limpio entrenar fuera de ArcGIS y usar ArcGIS para preparar datos e inferir/visualizar resultados.

## Primer experimento

Generar un dataset sintetico:

```powershell
python scripts/generate_synthetic_dataset.py --tiles 64 --size 128 --out data/synthetic
```

Entrenar:

```powershell
python scripts/train_unet.py --data data/synthetic --epochs 8 --batch-size 8 --out runs/flood_unet
```

Predecir un tile y exportarlo como GeoTIFF:

```powershell
python scripts/predict_tile.py --checkpoint runs/flood_unet/model.pt --tile data/synthetic/tile_0000.npz --out outputs/flood_probability.tif
```

Crear un archivo `.emd` de ejemplo para documentar como se integraria el modelo en ArcGIS:

```powershell
python scripts/export_emd.py --checkpoint runs/flood_unet/model.pt --out outputs/flood_unet.emd
```

## Capas reales sugeridas

Para pasar de sintetico a real, busca o genera:

- DEM/LiDAR: elevacion y pendientes.
- Huellas de edificios: poligonos rasterizados a la resolucion del DEM.
- Calles: ejes o superficies viales rasterizadas.
- Alcantarillado: tuberias, imbornales, diametros o capacidad estimada.
- Lluvia: intensidad/duracion/frecuencia o escenarios.
- Etiquetas: zonas inundadas historicas, manchas de inundacion de modelos hidraulicos, o simulaciones fisicas.

Todas las capas deben quedar alineadas: misma proyeccion, extension, resolucion, `NoData` y orden de canales.

## Integracion con ArcGIS

ArcGIS Pro puede ejecutar modelos de deep learning sobre rasters mediante herramientas como `Classify Pixels Using Deep Learning`, usando un archivo `.emd` o un paquete `.dlpk`.

Flujo recomendado:

1. Preparar capas en ArcGIS Pro.
2. Exportar rasters alineados por zona de entrenamiento.
3. Entrenar el modelo en Python/PyTorch.
4. Exportar `model.pt`, `flood_unet.emd` y una funcion raster de inferencia si se empaqueta como `.dlpk`.
5. Visualizar el GeoTIFF de salida en ArcGIS Pro.

El archivo de este repositorio `arcgis/flood_unet.emd.template.json` es una plantilla educativa, no un paquete `.dlpk` final.

## Roadmap

- [x] Dataset sintetico educativo.
- [x] U-Net basica en PyTorch.
- [x] Exportacion GeoTIFF.
- [x] Plantilla `.emd`.
- [ ] Preprocesado real con `arcpy`/`rasterio`.
- [ ] Rasterizacion de edificios, calles y alcantarillado desde GeoPackage/Shapefile.
- [ ] Validacion con IoU, F1, RMSE y mapas de error.
- [ ] Empaquetado `.dlpk` completo para ArcGIS Pro.
- [ ] Modelo temporal con lluvia por pasos horarios.

## Licencia

MIT, salvo que anadas datos con restricciones propias.

## Subir a GitHub

```powershell
git init
git add .
git commit -m "Initial flood deep learning ArcGIS project"
git branch -M main
git remote add origin https://github.com/TU-USUARIO/flood-dl-arcgis.git
git push -u origin main
```

No subas datasets grandes, checkpoints pesados ni resultados temporales; ya estan excluidos en `.gitignore`.

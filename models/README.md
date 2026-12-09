# models/

Pesos del modelo final de RAHU: **los mismos que generaron nuestra submission de Kaggle (0.49003)** y que carga el producto (`app/modelo.py`).

| Archivo | Contenido |
|---|---|
| `modelo_ensemble.pt` | Lista de 5 `state_dict` de PyTorch: las 5 redes **Net4** (FiLM por hora + convoluciones dilatadas, 9 lags del GFS). |
| `modelo_aux.npz` | Rejillas GFS y WRF, relieve, normalización (`mu_x`, `sd_x`), climatología (`clim`, `anom_sd`) y configuración (`cfg`: lags y mezcla). |
| `demo_gfs.npz` | Datos GFS de demostración (julio 2024) para usar la app sin internet. |

Si al descargar el repositorio en ZIP aparecen carpetas en vez de estos archivos, ejecuta `python reparar_models.py` desde la raíz.

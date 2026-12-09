# models/

<<<<<<< HEAD
Pesos del modelo final de RAHU: **los mismos que generaron nuestra submission de Kaggle (0.49003)** y que carga el producto (`app/modelo.py`).

| Archivo | Contenido |
|---|---|
| `modelo_ensemble.pt` | Lista de 5 `state_dict` de PyTorch: las 5 redes **Net4** (FiLM por hora + convoluciones dilatadas, 9 lags del GFS). |
| `modelo_aux.npz` | Rejillas GFS y WRF, relieve, normalización (`mu_x`, `sd_x`), climatología (`clim`, `anom_sd`) y configuración (`cfg`: lags y mezcla). |
| `demo_gfs.npz` | Datos GFS de demostración (julio 2024) para usar la app sin internet. |

Si al descargar el repositorio en ZIP aparecen carpetas en vez de estos archivos, ejecuta `python reparar_models.py` desde la raíz.
=======
Aquí van los **pesos de tu modelo final**: los mismos que generaron tu submission de Kaggle y que carga tu producto.

- Guarda solo los pesos, sin el estado del optimizador. Por ejemplo, en PyTorch: `torch.save(model.state_dict(), "models/modelo.pt")`.
- Si aun así pasan de **100 MB** (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README principal y aquí.

Link a los pesos (solo si no están en esta carpeta): [pegar link]
>>>>>>> 9c53f007dd56b2fc1eb9ff59ce80cf370563ef9f

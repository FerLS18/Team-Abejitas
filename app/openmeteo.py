"""Descarga el GFS de Open-Meteo sobre la grilla 17x13 de la competencia y lo deja en el formato del modelo.
Orden de variables: [RH %, T K, U m/s, V m/s]. Fila 0 = norte (igual que el GFS de la competencia).
Si no hay internet o la API falla, la app usa los datos de demostración guardados."""
import numpy as np
import pandas as pd
import requests

URL = 'https://api.open-meteo.com/v1/gfs'
VARS = 'relative_humidity_2m,temperature_2m,wind_speed_10m,wind_direction_10m'


def descargar(glat, glon, past_days=1, forecast_days=4, lote=50, timeout=60):
    pts = [(float(a), float(b)) for a in glat for b in glon]            # orden fila-columna
    series = []
    for s in range(0, len(pts), lote):
        sub = pts[s:s+lote]
        r = requests.get(URL, params=dict(
            latitude=','.join(f'{a:.4f}' for a, _ in sub), longitude=','.join(f'{b:.4f}' for _, b in sub),
            hourly=VARS, wind_speed_unit='ms', timezone='UTC', past_days=past_days, forecast_days=forecast_days),
            timeout=timeout)
        r.raise_for_status()
        j = r.json()
        series += j if isinstance(j, list) else [j]
    tiempos = pd.to_datetime(series[0]['hourly']['time'])
    n, H, Wd = len(tiempos), len(glat), len(glon)
    X = np.empty((n, H, Wd, 4), np.float32)
    for k, s in enumerate(series):
        i, j = divmod(k, Wd)
        h = s['hourly']
        ws = np.array(h['wind_speed_10m'], float); wd = np.radians(np.array(h['wind_direction_10m'], float))
        X[:, i, j, 0] = h['relative_humidity_2m']
        X[:, i, j, 1] = np.array(h['temperature_2m'], float) + 273.15
        X[:, i, j, 2] = -ws * np.sin(wd)        # U: componente hacia el este (dirección meteorológica = de dónde viene)
        X[:, i, j, 3] = -ws * np.cos(wd)        # V: componente hacia el norte
    t = np.array([k.strftime('%Y%m%d%H') for k in tiempos])
    ok = np.isfinite(X).all(axis=(1, 2, 3))
    return X[ok], t[ok]
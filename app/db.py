"""Acceso simple a Supabase (API REST). Si no hay credenciales o falla la conexión, usa archivos CSV locales.
Las credenciales van en .streamlit/secrets.toml (supabase_url, supabase_key). NO se suben al repositorio."""
import math
import os

import pandas as pd
import requests

DIR = os.path.dirname(os.path.abspath(__file__))


def _cred(secrets):
    try:
        return secrets['supabase_url'].rstrip('/'), secrets['supabase_key']
    except Exception:
        return None, None


def _head(key, extra=None):
    h = {'apikey': key, 'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
    h.update(extra or {})
    return h


def _limpio(fila):
    """Cambia NaN por None para que el JSON sea válido."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in fila.items()}


def insertar(tabla, fila, secrets=None, opcionales=()):
    """Guarda una fila. Devuelve 'supabase' o 'local' (archivo <tabla>.csv).
    opcionales: columnas nuevas que quizá aún no existen en Supabase; si el envío falla, se reintenta sin ellas."""
    fila = _limpio(fila)
    url, key = _cred(secrets)
    if url:
        intentos = [fila] + ([{k: v for k, v in fila.items() if k not in opcionales}] if opcionales else [])
        for f in intentos:
            try:
                r = requests.post(f'{url}/rest/v1/{tabla}', json=f, timeout=15, headers=_head(key, {'Prefer': 'return=minimal'}))
                r.raise_for_status()
                return 'supabase'
            except requests.RequestException:
                continue  # si Supabase falla, no se pierde el dato: queda en el CSV local
    ruta = os.path.join(DIR, f'{tabla}.csv')
    pd.DataFrame([fila]).to_csv(ruta, mode='a', header=not os.path.exists(ruta), index=False)
    return 'local'


def leer(tabla, secrets=None, orden='id'):
    """Devuelve (DataFrame o None, origen). Lee de Supabase si hay credenciales; si no, del CSV local."""
    url, key = _cred(secrets)
    if url:
        try:
            r = requests.get(f'{url}/rest/v1/{tabla}', params={'select': '*', 'order': f'{orden}.asc'}, timeout=15, headers=_head(key))
            r.raise_for_status()
            return pd.DataFrame(r.json()), 'supabase'
        except requests.RequestException:
            pass
    ruta = os.path.join(DIR, f'{tabla}.csv')
    return (pd.read_csv(ruta) if os.path.exists(ruta) else None), 'local'

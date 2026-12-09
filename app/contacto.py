"""Guarda el contacto (correo o WhatsApp) de quien quiere recibir avisos.
Si hay credenciales de Supabase en .streamlit/secrets.toml las usa; si no, guarda un archivo local contactos.csv.
Las credenciales NO van en el repositorio: ver README_PRODUCTO.md."""
import re
from datetime import datetime

import db


def valido(texto):
    t = texto.strip()
    return bool(re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+', t) or re.fullmatch(r'\+?\d[\d\s-]{7,14}\d', t))


def guardar(contacto, laguna, secrets=None):
    """Devuelve 'supabase' o 'local'. Lanza ValueError si el contacto no parece un correo ni un teléfono."""
    if not valido(contacto):
        raise ValueError('Escribe un correo o un número de teléfono válido.')
    fila = dict(contacto=contacto.strip(), laguna=laguna, creado=datetime.now().isoformat(timespec='seconds'))
    return db.insertar('contactos', fila, secrets)

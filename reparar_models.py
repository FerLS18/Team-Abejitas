"""Reconstruye los archivos de models/ cuando se descargaron "descomprimidos" (como carpetas).
Uso (desde la carpeta producto):   python reparar_models.py
No borra nada: crea modelo_aux.npz, demo_gfs.npz y modelo_ensemble.pt a partir de las carpetas."""
import os, zipfile
import numpy as np

CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
for nombre in ['modelo_aux', 'demo_gfs']:
    d = os.path.join(CARPETA, nombre)
    destino = os.path.join(CARPETA, nombre + '.npz')
    if os.path.isdir(d) and not os.path.exists(destino):
        datos = {os.path.splitext(f)[0]: np.load(os.path.join(d, f), allow_pickle=False)
                 for f in sorted(os.listdir(d)) if f.endswith('.npy')}
        np.savez(destino, **datos)
        print('Reconstruido', destino, '->', sorted(datos))

d = os.path.join(CARPETA, 'modelo_ensemble')
destino = os.path.join(CARPETA, 'modelo_ensemble.pt')
if os.path.isdir(d) and not os.path.exists(destino):
    raiz = os.path.join(d, 'modelo_ensemble') if os.path.isdir(os.path.join(d, 'modelo_ensemble')) else d
    with zipfile.ZipFile(destino, 'w', zipfile.ZIP_STORED) as z:
        pk = os.path.join(raiz, 'data.pkl')
        z.write(pk, 'modelo_ensemble/data.pkl')                     # data.pkl va primero
        for base, _, archivos in os.walk(raiz):
            for f in sorted(archivos):
                ruta = os.path.join(base, f)
                if os.path.abspath(ruta) == os.path.abspath(pk):
                    continue
                z.write(ruta, 'modelo_ensemble/' + os.path.relpath(ruta, raiz).replace(os.sep, '/'))
    print('Reconstruido', destino)

print('Archivos en models/:', sorted(f for f in os.listdir(CARPETA) if os.path.isfile(os.path.join(CARPETA, f))))

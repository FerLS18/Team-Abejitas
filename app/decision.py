"""Lógica de decisión del producto RAHU (sin interfaz).

Convierte el pronóstico de 3 km del modelo (y el GFS de 27 km interpolado) en lo que necesita quien organiza una salida:
horas aptas, mejor ventana, confianza y dónde el GFS daría otra decisión.

IMPORTANTE: los umbrales (temperatura máxima y viento máximo) son valores de EJEMPLO, editables por la agencia.
No son criterios oficiales de INAIGEM ni de ninguna institución.
"""
import csv
import os
import unicodedata

import numpy as np
import pandas as pd

APTO, DUDOSO, NO_APTO, FUERA = 0, 1, 2, 3
NOMBRE_ESTADO = {APTO: 'Apto', DUDOSO: 'Dudoso', NO_APTO: 'No apto', FUERA: 'Fuera del horario de campo'}
HORAS_MIN_VENTANA = 3          # una ventana útil dura al menos 3 horas seguidas
MARGEN_T_GFS = 0.5             # °C de margen para "dudoso" cuando no hay dispersión del ensemble
MARGEN_V = 1.0                 # m/s de margen para "dudoso"
SIGMA_CONF_BAJA = 0.8          # °C: dispersión mediana entre redes a partir de la cual la confianza es baja (ejemplo)
PERMANENCIA_H = 1               # horas que el grupo se queda en la laguna (supuesto editable)
CIERRE_INGRESO_H = 15          # SERNANP: el ingreso al parque cierra hacia las 15:00-15:30 (confirmar con la jefatura)
MESES = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic']
DIAS = ['lun', 'mar', 'mié', 'jue', 'vie', 'sáb', 'dom']


# ------------------------------------------------------------------ datos de lagunas
def cargar_lagunas(ruta):
    with open(ruta, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))
    for r in filas:
        r['lat'] = float(r['lat']); r['lon'] = float(r['lon']); r['altitud_m'] = float(r['altitud_m'])
        r['subida_h'] = int(float(r.get('subida_h') or 3)); r['bajada_h'] = int(float(r.get('bajada_h') or 3))
    return filas


def celda_wrf(wlat, wlon, lat, lon):
    """Índices (fila, columna) de la celda de 3 km más cercana. Fila 0 = sur."""
    return int(np.argmin(np.abs(wlat - lat))), int(np.argmin(np.abs(wlon - lon)))


def bilineal_gfs(X, glat, glon, lat, lon):
    """Interpola el GFS (n,17,13,4) al punto (lat, lon). Devuelve (n,4). Fila 0 del GFS = norte."""
    fy = (lat - glat[0]) / (glat[1] - glat[0])
    fx = (lon - glon[0]) / (glon[1] - glon[0])
    y0 = int(np.clip(np.floor(fy), 0, len(glat) - 2)); x0 = int(np.clip(np.floor(fx), 0, len(glon) - 2))
    wy = float(np.clip(fy - y0, 0, 1)); wx = float(np.clip(fx - x0, 0, 1))
    return ((1 - wy) * (1 - wx) * X[:, y0, x0] + (1 - wy) * wx * X[:, y0, x0 + 1]
            + wy * (1 - wx) * X[:, y0 + 1, x0] + wy * wx * X[:, y0 + 1, x0 + 1])


# ------------------------------------------------------------------ clasificación por factores
# Criterios del equipo (ejemplos editables, NO oficiales). Cada hora se mira con cuatro factores y gana el peor:
#   deshielo : temperatura en la laguna. Hasta `tmax` el hielo se mantiene firme o se derrite poco; sobre `tmax` es el
#              deshielo normal de mediodía (cuidado: agua, barro, hielo que cae del glaciar); sobre tmax + DESHIELO_FUERTE
#              el deshielo es fuerte (más caídas de hielo y piedras).
#   lluvia   : humedad relativa en la laguna. Con aire casi saturado hay nube o niebla a la altura de la laguna y es
#              probable la lluvia o la nieve (y los nevados no se ven).
#   viento   : velocidad frente a `vmax` (más bajo si el perfil lo pide).
#   frío     : sensación térmica con viento.
DESHIELO_FUERTE = 3.0          # °C por encima de tmax: deshielo fuerte
RH_NUBES = 88.0                # % desde el que suele haber nubes bajas
RH_LLUVIA = 95.0               # % desde el que el aire está casi saturado: niebla y lluvia o nieve probables
FRIO_CUIDADO, FRIO_FUERTE = -5.0, -10.0     # sensación térmica (°C)
FACTORES = ('deshielo', 'lluvia', 'viento', 'frio')


def sensacion_termica(T, V):
    """Sensación térmica con viento (fórmula de Environment Canada / NWS); V en m/s."""
    T = np.asarray(T, float); kmh = np.asarray(V, float) * 3.6
    wc = 13.12 + 0.6215 * T - 11.37 * np.power(np.maximum(kmh, 0.1), 0.16) + 0.3965 * T * np.power(np.maximum(kmh, 0.1), 0.16)
    return np.where((T <= 10) & (kmh > 4.8), wc, T)


def factores(T, V, tmax, vmax, sigma_T=None, RH=None):
    """Nivel por hora de cada factor: 0 bien, 1 con cuidado, 2 mejor no. Devuelve dict de arrays."""
    T = np.asarray(T, float); V = np.asarray(V, float)
    mT = MARGEN_T_GFS if sigma_T is None else np.maximum(MARGEN_T_GFS, 2.0 * np.asarray(sigma_T, float))
    f = dict(deshielo=np.where(T > tmax + DESHIELO_FUERTE + mT, 2, np.where(T > tmax, 1, 0)),
             viento=np.where(V > vmax + MARGEN_V, 2, np.where(V > vmax - MARGEN_V, 1, 0)))
    s = sensacion_termica(T, V)
    f['frio'] = np.where(s < FRIO_FUERTE, 2, np.where(s < FRIO_CUIDADO, 1, 0))
    if RH is None:
        f['lluvia'] = np.zeros(T.shape, int)
    else:
        RH = np.asarray(RH, float)
        f['lluvia'] = np.where(RH >= RH_LLUVIA, 2, np.where(RH >= RH_NUBES, 1, 0))
    return {k: f[k].astype(int) for k in FACTORES}


def clasificar(T, V, tmax, vmax, sigma_T=None, RH=None):
    """Código por hora: 0 apto, 1 dudoso, 2 no apto = el peor de los cuatro factores (ver `factores`)."""
    f = factores(T, V, tmax, vmax, sigma_T, RH)
    return np.max(np.stack([f[k] for k in FACTORES]), axis=0).astype(int)


def _corridas(mask):
    """Lista de (inicio, fin_exclusivo) de corridas consecutivas de True."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def mejor_ventana(codigos):
    """(inicio, fin_exclusivo, tipo) de la corrida más larga de horas aptas; si no hay, la de horas aptas o dudosas.
    tipo = 'apta' | 'dudosa' | None. Solo cuenta si dura al menos HORAS_MIN_VENTANA."""
    for tipo, mask in (('apta', codigos == APTO), ('dudosa', codigos <= DUDOSO)):
        c = [r for r in _corridas(mask) if r[1] - r[0] >= HORAS_MIN_VENTANA]
        if c:
            a, b = max(c, key=lambda r: r[1] - r[0])
            return a, b, tipo
    return None, None, None


def estado_laguna(codigos):
    a, b, tipo = mejor_ventana(codigos)
    if tipo == 'apta':
        return APTO
    if tipo == 'dudosa':
        return DUDOSO
    return NO_APTO


# ------------------------------------------------------------------ análisis por laguna
def analizar_laguna(lag, P, S, X, glat, glon, wlat, wlon, horas_lima, idx, tmax, vmax, h_ini=6, h_fin=17):
    """P, S: media y dispersión del modelo (H,70,35,4) para las horas de la ventana.
    X: GFS completo (n,17,13,4); idx: índices de la ventana dentro de X. horas_lima: DatetimeIndex (H)."""
    iy, ix = celda_wrf(wlat, wlon, lag['lat'], lag['lon'])
    Tm = P[:, iy, ix, 1] - 273.15
    Vm = np.hypot(P[:, iy, ix, 2], P[:, iy, ix, 3])
    RHm = P[:, iy, ix, 0]
    sT = S[:, iy, ix, 1]
    g = bilineal_gfs(X[idx], glat, glon, lag['lat'], lag['lon'])
    Tg = g[:, 1] - 273.15
    Vg = np.hypot(g[:, 2], g[:, 3])
    RHg = g[:, 0]
    campo = np.asarray((horas_lima.hour >= h_ini) & (horas_lima.hour < h_fin))     # solo se sale a campo de día
    fac = factores(Tm, Vm, tmax, vmax, sT, RHm)
    cod_m = np.where(campo, clasificar(Tm, Vm, tmax, vmax, sT, RHm), FUERA)
    cod_g = np.where(campo, clasificar(Tg, Vg, tmax, vmax, None, RHg), FUERA)
    a, b, tipo = mejor_ventana(cod_m)
    ag, bg, tipog = mejor_ventana(cod_g)
    conf_baja = bool(np.median(sT) > SIGMA_CONF_BAJA)
    est = estado_laguna(cod_m)
    if conf_baja and est == APTO:
        est = DUDOSO                      # con confianza baja no se afirma "apto"
    est_g = estado_laguna(cod_g)
    return dict(
        nombre=lag['nombre'], subida_h=lag.get('subida_h', 3), bajada_h=lag.get('bajada_h', 3), altitud=lag['altitud_m'], lat=lag['lat'], lon=lag['lon'], celda=(iy, ix),
        horas=horas_lima, Tm=Tm, Vm=Vm, RHm=RHm, sT=sT, Tg=Tg, Vg=Vg, RHg=RHg, cod_m=cod_m, cod_g=cod_g, fac=fac,
        horas_aptas=int((cod_m == APTO).sum()), horas_aptas_gfs=int((cod_g == APTO).sum()),
        ventana=(a, b, tipo), ventana_gfs=(ag, bg, tipog),
        h_ini=h_ini, h_fin=h_fin, estado=est, estado_gfs=est_g, distinto=bool(est != est_g),
        horas_campo=int(campo.sum()), campo=campo,
        pct_horas_distintas=float(np.mean((cod_m == APTO)[campo] != (cod_g == APTO)[campo]) * 100) if campo.any() else 0.0,
        brecha_media=float(np.mean(np.abs(Tm - Tg)[campo])) if campo.any() else float(np.mean(np.abs(Tm - Tg))), conf_baja=conf_baja, sigma_med=float(np.median(sT)),
        horas_sobre_cero=int((Tm > 0).sum()), fuente_gfs_tipo='interpolación bilineal del GFS de 27 km')


def orden_prioridad(res):
    """Apto primero, luego dudoso, luego no apto; dentro de cada grupo, más horas aptas primero."""
    rango = {APTO: 0, DUDOSO: 1, NO_APTO: 2}
    return sorted(res, key=lambda r: (rango[r['estado']], -r['horas_aptas']))


# ------------------------------------------------------------------ texto
def fmt_hora(ts):
    return ts.strftime('%H:%M')


def dia_relativo(ts, ref):
    d = (ts.normalize() - ref.normalize()).days
    return {0: 'hoy', 1: 'mañana', 2: 'pasado mañana'}.get(d, f'{DIAS[ts.weekday()]} {ts.day} {MESES[ts.month - 1]}')


def texto_ventana(r, ref, gfs=False):
    a, b, tipo = r['ventana_gfs'] if gfs else r['ventana']
    if tipo is None:
        return 'Sin ventana de 3 h o más'
    h = r['horas']
    fin = h[b - 1] + pd.Timedelta(hours=1)
    return f"{dia_relativo(h[a], ref)} {fmt_hora(h[a])}–{fmt_hora(fin)}" + (' (dudosa)' if tipo == 'dudosa' else '')


def motivo(r, tmax, vmax):
    a, b, tipo = r['ventana']
    if r['estado'] == APTO:
        h = r['horas']; fin = h[b - 1] + pd.Timedelta(hours=1)
        return f"Temperatura bajo {tmax:.1f} °C y viento menor a {vmax:.0f} m/s entre las {fmt_hora(h[a])} y las {fmt_hora(fin)} h."
    if r['estado'] == DUDOSO:
        if r['conf_baja']:
            return 'Las redes del modelo discrepan entre sí (confianza baja): no se afirma que sea apto.'
        return 'Hay horas cercanas al límite de temperatura o de viento; la ventana es dudosa.'
    return f"Ninguna franja de {HORAS_MIN_VENTANA} h o más cumple temperatura bajo {tmax:.1f} °C y viento menor a {vmax:.0f} m/s."


def resumen_whatsapp(r, ref, tmax, vmax, origen):
    i = int(np.argmax(r['cod_m'] == APTO)) if (r['cod_m'] == APTO).any() else 0
    lineas = [
        f"{r['nombre']} ({r['altitud']:.0f} m) · próximas {len(r['horas'])} h",
        f"Estado: {NOMBRE_ESTADO[r['estado']].upper()} · {r['horas_aptas']} de {r['horas_campo']} horas de campo aptas (solo de día)",
        f"Mejor ventana: {texto_ventana(r, ref)}",
        f"GFS 27 km (gratuito): {r['Tg'][i]:.1f} °C · Modelo 3 km: {r['Tm'][i]:.1f} °C (en la primera hora apta)" if (r['cod_m'] == APTO).any()
        else f"GFS 27 km (gratuito): {r['Tg'][0]:.1f} °C · Modelo 3 km: {r['Tm'][0]:.1f} °C (primera hora)",
        f"El pronóstico gratuito diría: {NOMBRE_ESTADO[r['estado_gfs']]}" + (' (difiere)' if r['distinto'] else ' (coincide)'),
        f"Confianza: {'baja' if r['conf_baja'] else 'alta'} · Umbrales de ejemplo: T < {tmax:.1f} °C, viento < {vmax:.0f} m/s",
        f"Datos GFS: {origen}. Pronóstico de apoyo. No predice aluviones.",
    ]
    return '\n'.join(lineas)


# ------------------------------------------------------------------ asistente sin modelo de lenguaje
def _norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    return ''.join(c for c in s if unicodedata.category(c) != 'Mn')


def responder(pregunta, res, sel, ref, tmax, vmax, iso=None):
    """Responde con plantillas a partir de los resultados calculados. No usa ningún modelo de lenguaje."""
    q = _norm(pregunta)
    por_nombre = {_norm(r['nombre']): r for r in res}
    lag = next((r for k, r in por_nombre.items() if k in q or _norm(r['nombre'].replace('Laguna ', '')) in q), None)
    lag = lag or next((r for r in res if r['nombre'] == sel), res[0])
    n = len(lag['horas'])

    if any(k in q for k in ('ventana', 'mejor hora', 'cuando salir', 'a que hora', 'hora salgo', 'hora salir', 'salida')):
        pl = [texto_plan(p, ref) for p in plan_salida(lag, lag.get('h_ini', 6), lag.get('h_fin', 17), tmax, vmax)]
        return (f"{lag['nombre']} ({NOMBRE_ESTADO[lag['estado']].lower()}). " + ' | '.join(pl) +
                f" Criterio: T < {tmax:.1f} °C y viento < {vmax:.0f} m/s en la laguna (umbrales de ejemplo); subida de {lag['subida_h']} h y bajada de {lag['bajada_h']} h.")
    if any(k in q for k in ('difiere', 'distint', 'gfs', 'brecha', 'engan', 'gratuito')):
        o = sorted(res, key=lambda r: -r['pct_horas_distintas'])
        top = o[0]
        dif = [r['nombre'] for r in res if r['distinto']]
        txt = (f"Donde más difieren las decisiones es {top['nombre']}: en {top['pct_horas_distintas']:.0f} % de las {n} horas el GFS y el modelo "
               f"no coinciden en apto / no apto (brecha media {top['brecha_media']:.1f} °C). ")
        txt += (f"El estado general cambia en: {', '.join(dif)}." if dif else 'El estado general coincide en todas las lagunas.')
        return txt
    if any(k in q for k in ('sobre 0', 'sobre cero', 'horas sobre', 'por encima de 0')):
        off = 2 if 'pasado' in q else 1 if 'manana' in q else 0 if 'hoy' in q else None
        if off is None:
            return (f"{lag['nombre']}: {lag['horas_sobre_cero']} de {n} horas con temperatura sobre 0 °C según el modelo de 3 km. "
                    f"Con el GFS de 27 km serían {int((lag['Tg'] > 0).sum())}.")
        dia = (ref.normalize() + pd.Timedelta(days=off)).date()
        m = np.array([h.date() == dia for h in lag['horas']])
        if not m.any():
            return 'Ese día no está dentro del pronóstico disponible.'
        nombre_dia = {0: 'hoy', 1: 'mañana', 2: 'pasado mañana'}[off]
        return (f"{lag['nombre']}, {nombre_dia}: {int((lag['Tm'][m] > 0).sum())} de {int(m.sum())} horas con temperatura sobre 0 °C según el modelo de 3 km "
                f"(máxima {lag['Tm'][m].max():.1f} °C). Con el GFS de 27 km serían {int((lag['Tg'][m] > 0).sum())}.")
    if any(k in q for k in ('confia', 'seguro', 'seguridad', 'certeza')):
        baja = [r['nombre'] for r in res if r['conf_baja']]
        return ("Confianza baja en: " + ', '.join(baja) + '. ' if baja else 'La confianza es alta en todas las lagunas hoy. ') + \
               f"Se mide por el desacuerdo entre las redes del modelo (mediana en {lag['nombre']}: {lag['sigma_med']:.2f} °C). " \
               'Importante: el modelo imita al WRF, no a observaciones.'
    if 'isoterma' in q or 'congel' in q:
        if iso is None or not np.isfinite(iso).any():
            return 'No se pudo estimar la isoterma de 0 °C con este pronóstico.'
        return (f"La isoterma de 0 °C estaría entre {np.nanmin(iso):.0f} y {np.nanmax(iso):.0f} m s. n. m. en las próximas {n} h "
                f"(estimación por regresión de temperatura contra altitud).")
    if 'viento' in q:
        return f"{lag['nombre']}: viento máximo de {lag['Vm'].max():.1f} m/s en las próximas {n} h (modelo 3 km); el GFS indicaría {lag['Vg'].max():.1f} m/s."
    if any(k in q for k in ('salir', 'salimos', 'apto', 'hoy', 'ir ')):
        o = orden_prioridad(res)
        return 'Prioridad de salida: ' + '; '.join(f"{r['nombre']} ({NOMBRE_ESTADO[r['estado']].lower()}, {r['horas_aptas']} h aptas)" for r in o) + '.'
    return ('Puedo responder con el pronóstico calculado: pregunta por la mejor ventana de una laguna, dónde difiere el GFS, '
            'las horas sobre 0 °C, la confianza, el viento o la isoterma.')


# ------------------------------------------------------------------ sol (cálculo astronómico, sin datos externos)
def amanecer_atardecer(fecha, lat, lon, utc=-5):
    """Hora local aproximada de amanecer y atardecer (algoritmo NOAA). Ignora la sombra de las montañas."""
    import math
    n = pd.Timestamp(fecha).dayofyear
    g = 2 * math.pi / 365 * (n - 1)
    eq = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
           - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    c = (math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(dec))) - math.tan(la) * math.tan(dec)
    ha = math.degrees(math.acos(max(-1, min(1, c))))
    sal = 720 - 4 * (lon + ha) - eq + utc * 60
    pue = 720 - 4 * (lon - ha) - eq + utc * 60
    base = pd.Timestamp(fecha).normalize()
    return base + pd.Timedelta(minutes=sal), base + pd.Timedelta(minutes=pue)


# ------------------------------------------------------------------ plan de salida (qué hora salir, llegar y volver)
def plan_salida(r, h_ini, h_fin, tmax=None, vmax=None, perm=PERMANENCIA_H):
    """Para cada día del pronóstico elige la hora de salida más temprana tal que:
       llegada = salida + subida;  permanencia = [llegada, llegada + perm);  regreso = llegada + perm + bajada.
       - Las horas de permanencia en la laguna deben ser APTO (o DUDOSO si no hay otra opción).
       - Las horas de subida y bajada no pueden ser NO_APTO.
       - salida >= h_ini, regreso <= h_fin y salida <= CIERRE_INGRESO_H.
       Si ninguna salida cumple, 'tipo' = 'riesgo': se devuelve la salida cuya estancia en la laguna pasa menos
       del umbral (exceso en °C y m/s), para que el usuario vea la opción menos expuesta; no es una recomendación.
       Es una búsqueda exhaustiva sobre las horas de cada día (sin ajuste ni predicción adicional)."""
    sub, baj = int(r['subida_h']), int(r['bajada_h'])
    cod = {(h.date(), h.hour): int(c) for h, c in zip(r['horas'], r['cod_m'])}
    Tm = {(h.date(), h.hour): float(t) for h, t in zip(r['horas'], r['Tm'])}
    Vm = {(h.date(), h.hour): float(v) for h, v in zip(r['horas'], r['Vm'])}
    out = []
    for dia in sorted({h.date() for h in r['horas']}):
        mejor = None
        for tipo, ok_perm in (('apta', {APTO}), ('dudosa', {APTO, DUDOSO})):
            for s in range(h_ini, min(h_fin, CIERRE_INGRESO_H) + 1):
                a = s + sub; v = a + perm + baj
                if v > h_fin:
                    break
                ruta = [cod.get((dia, h)) for h in range(s, v)]
                if any(c is None for c in ruta):
                    continue
                estancia = [cod[(dia, h)] for h in range(a, a + perm)]
                trayecto = [cod[(dia, h)] for h in list(range(s, a)) + list(range(a + perm, v))]
                if all(c in ok_perm for c in estancia) and all(c != NO_APTO and c != FUERA for c in trayecto):
                    mejor = dict(dia=dia, salir=s, llegar=a, volver=v, tipo=tipo,
                                 T=max(Tm[(dia, h)] for h in range(a, a + perm)), V=max(Vm[(dia, h)] for h in range(a, a + perm)))
                    break
            if mejor:
                break
        if mejor is None and tmax is not None:
            for s in range(h_ini, min(h_fin, CIERRE_INGRESO_H) + 1):
                a = s + sub; v = a + perm + baj
                if v > h_fin:
                    break
                if any((dia, h) not in Tm for h in range(s, v)):
                    continue
                eT = max(Tm[(dia, h)] for h in range(a, a + perm)) - (tmax + DESHIELO_FUERTE)
                eV = max(Vm[(dia, h)] for h in range(a, a + perm)) - vmax
                # cuánto riesgo acumula el recorrido: la estancia en la laguna pesa el doble
                exc = (2 * sum(cod[(dia, h)] for h in range(a, a + perm)) + sum(cod[(dia, h)] for h in list(range(s, a)) + list(range(a + perm, v)))
                       + 0.1 * (max(eT, 0.0) + max(eV, 0.0)))
                if mejor is None or exc < mejor['exceso'] - 1e-9:
                    mejor = dict(dia=dia, salir=s, llegar=a, volver=v, tipo='riesgo', exceso=exc, exceso_T=eT, exceso_V=eV,
                                 T=max(Tm[(dia, h)] for h in range(a, a + perm)), V=max(Vm[(dia, h)] for h in range(a, a + perm)))
        out.append(mejor or dict(dia=dia, salir=None, llegar=None, volver=None, tipo=None))
    return out


def texto_plan(p, ref):
    d = pd.Timestamp(p['dia'])
    nombre = dia_relativo(d, ref)
    if p['tipo'] is None:
        return f"{nombre}: no hay una salida posible en el horario de campo"
    if p['tipo'] == 'riesgo':
        return f"{nombre}: NO recomendada; la menos expuesta sería salir {p['salir']:02d}:00 y llegar {p['llegar']:02d}:00"
    cond = '' if p['tipo'] == 'apta' else ' (condiciones dudosas en la laguna)'
    return f"{nombre}: salir {p['salir']:02d}:00 · llegar {p['llegar']:02d}:00 · volver antes de {p['volver']:02d}:00{cond}"


def mejor_global(res, h_ini, h_fin, tmax, vmax):
    """Mejor opción entre todas las lagunas: primero salida apta, luego dudosa, luego la menos expuesta.
    Devuelve (laguna, plan) o (None, None)."""
    rango = {'apta': 0, 'dudosa': 1, 'riesgo': 2}
    mejor = None
    for r in res:
        for p in plan_salida(r, h_ini, h_fin, tmax, vmax):
            if not p['tipo']:
                continue
            k = (rango[p['tipo']], p.get('exceso', 0.0), p['dia'], p['salir'])
            if mejor is None or k < mejor[0]:
                mejor = (k, r, p)
    return (mejor[1], mejor[2]) if mejor else (None, None)


def mensaje_clientes(r, p, ref, decision, implementos, precauciones):
    """Plan listo para compartir por WhatsApp con quien te acompaña o con familia. Solo usa datos calculados y listas con fuente."""
    if not p or p.get('tipo') in (None, 'riesgo'):
        return (f"Plan para {r['nombre']} ({r['altitud']:.0f} m): según el pronóstico, mejor otro día. "
                f"Pronóstico de apoyo; no predice aluviones. Alertas oficiales: IGP y CENMGEM.")
    cuando = dia_relativo(pd.Timestamp(p['dia']), ref)
    L = [f"Mi visita a {r['nombre']} ({r['altitud']:.0f} m) · {cuando}",
         f"Decisión: {decision}",
         f"Salgo {p['salir']:02d}:00 · llego ~{p['llegar']:02d}:00 · vuelvo ~{p['volver']:02d}:00",
         f"En la laguna se esperan {p['T']:.1f} °C y viento de {p['V']:.1f} m/s.",
         "Llevo: " + '; '.join(implementos[:8]) + '.',
         "Precauciones: " + ' '.join(t for t, _ in precauciones[:2]),
         "Pronóstico de apoyo; las condiciones pueden cambiar. Alertas oficiales: IGP y CENMGEM."]
    return '\n'.join(L)

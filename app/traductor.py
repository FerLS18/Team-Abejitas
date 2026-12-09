"""Traductor del pronóstico: convierte números (°C, m/s, %, isoterma) en frases para un turista, en segunda persona.

No calcula nada nuevo: solo describe lo que ya calculan el modelo y decision.py. Las comparaciones ("como una refrigeradora")
son orientativas, para que cualquier persona entienda la cifra sin saber meteorología.
"""
import numpy as np
import pandas as pd

APTA, DUDOSA, RIESGO = 'apta', 'dudosa', 'riesgo'


# ------------------------------------------------------------------ cifras -> frases
def sensacion(t, v):
    """Sensación térmica (°C) con la fórmula de viento-frío; igual a la temperatura si no aplica."""
    kmh = float(v) * 3.6
    if t > 10 or kmh <= 4.8:
        return float(t)
    return float(13.12 + 0.6215 * t - 11.37 * kmh ** 0.16 + 0.3965 * t * kmh ** 0.16)


def frase_temp(t):
    if t < -5:
        return 'Muy frío, como dentro de un congelador'
    if t < 0:
        return 'Se siente bajo cero: necesitas guantes y gorro'
    if t < 5:
        return 'Frío, como dentro de una refrigeradora'
    if t < 10:
        return 'Fresco, como una mañana fría en la sierra'
    if t < 16:
        return 'Templado: con una casaca ligera estás bien'
    return 'Agradable al sol'


def frase_viento(v):
    kmh = v * 3.6
    if v < 2:
        return f'Casi sin viento ({kmh:.0f} km/h)'
    if v < 5:
        return f'Brisa suave ({kmh:.0f} km/h): apenas la sientes'
    if v < 8:
        return f'Viento moderado ({kmh:.0f} km/h): mueve tu ropa y enfría rápido'
    if v < 11:
        return f'Viento fuerte ({kmh:.0f} km/h): cuesta caminar en zonas abiertas'
    return f'Viento muy fuerte ({kmh:.0f} km/h): peligroso en bordes y crestas'


def frase_cielo(rh):
    if rh >= 90:
        return 'Aire muy húmedo: es probable que haya nubes o niebla y que los nevados se tapen'
    if rh >= 75:
        return 'Puede haber nubes que tapen los nevados por ratos'
    if rh >= 50:
        return 'Humedad normal: buenas probabilidades de ver los nevados'
    return 'Aire seco: menos nubes, pero el sol de altura quema rápido'


def _m(x):
    """Metros con espacio de miles: 5 208 m."""
    return f'{x:,.0f}'.replace(',', ' ') + ' m'


def frase_hielo(iso, altitud):
    """Isoterma de 0 °C frente a la altitud de la laguna."""
    if iso is None or not np.isfinite(iso):
        return None
    d = iso - altitud
    if d > 150:
        return (f'El nivel de congelación estará a unos {_m(iso)}, {_m(d)} por encima de la laguna: no habrá hielo alrededor '
                'y los glaciares de arriba se derretirán más (más agua y barro en el camino).')
    if d < -150:
        return f'El nivel de congelación estará a unos {_m(iso)}, por debajo de la laguna: puede haber escarcha o hielo en el sendero. Pisa con cuidado.'
    return f'El nivel de congelación estará casi a la altura de la laguna ({_m(iso)}): habrá charcos que se congelan y se derriten.'



def titulo(tipo, conf_baja):
    """Título del consejo, hablándole a la persona."""
    if tipo == APTA and not conf_baja:
        return '¡Buen día para ir!', 'ok'
    if tipo in (APTA, DUDOSA):
        return 'Puedes ir, con cuidado', 'dd'
    return 'Mejor otro día', 'rk'


# ------------------------------------------------------------------ el porqué, por tramos del día
NIVEL_CLS = {0: 'ok', 1: 'dd', 2: 'rk'}
TRAMOS = (('Temprano', None, 10), ('Mediodía', 10, 13), ('Tarde', 13, None))


def _frase_factor(f, nivel, T, RH, V, S):
    if f == 'deshielo':
        return (f'deshielo fuerte (hasta {T:.0f} °C en la laguna): más hielo y piedras que caen del glaciar' if nivel == 2 else
                f'el hielo se derrite (hasta {T:.0f} °C): sendero con agua y barro, aléjate del pie del glaciar')
    if f == 'lluvia':
        return (f'aire casi saturado ({min(RH, 100):.0f} % de humedad): niebla en la laguna y lluvia o nieve probables, los nevados se tapan' if nivel == 2 else
                f'nubes bajas ({RH:.0f} % de humedad) que pueden tapar los nevados')
    if f == 'viento':
        return f'viento fuerte de {V * 3.6:.0f} km/h: cuesta caminar en zonas abiertas' if nivel == 2 else f'viento de {V * 3.6:.0f} km/h, cerca de tu límite'
    return f'frío intenso: se siente como {round(S)} °C'


def _frases(r, ks):
    """Frases de los factores que mandan (el nivel más alto) en las horas ks. Devuelve (nivel, [frases])."""
    ks = list(ks)
    if not ks:
        return 0, []
    fac = r['fac']
    niv = {f: int(np.max(fac[f][ks])) for f in fac}
    top = max(niv.values())
    if top == 0:
        return 0, []
    T = float(np.nanmax(r['Tm'][ks])); RH = float(np.nanmax(r['RHm'][ks])); V = float(np.nanmax(r['Vm'][ks]))
    S = min(sensacion(float(t), float(v)) for t, v in zip(r['Tm'][ks], r['Vm'][ks]))
    return top, [_frase_factor(f, top, T, RH, V, S) for f in ('lluvia', 'deshielo', 'viento', 'frio') if niv[f] == top]


def _horas(r, dia, desde, hasta):
    d = pd.Timestamp(dia).date()
    return [k for k, h in enumerate(r['horas']) if h.date() == d and desde <= h.hour < hasta]


def bloques_dia(r, dia, h_ini, h_fin):
    """Cómo cambia el día en la laguna: [(nombre, 'HH–HH h', cls ok|dd|rk, frase)]."""
    out = []
    for nombre, a, b in TRAMOS:
        a = h_ini if a is None else max(a, h_ini); b = h_fin if b is None else min(b, h_fin)
        ks = _horas(r, dia, a, b)
        if not ks:
            continue
        nivel, fr = _frases(r, ks)
        if nivel == 0:
            rh = float(np.nanmax(r['RHm'][ks]))
            fr = [f"{np.nanmin(r['Tm'][ks]):.0f} a {np.nanmax(r['Tm'][ks]):.0f} °C, poco viento y "
                  + ('cielo despejado' if rh < 75 else 'algunas nubes') + ': buen momento']
        txt = '; '.join(fr)
        if nivel > 0:
            buenas = [r['horas'][k].hour for k in ks if max(int(r['fac'][f][k]) for f in r['fac']) == 0]
            if buenas:   # tramos seguidos de horas sin problemas dentro del bloque
                runs, ini_ = [], buenas[0]
                for x, y in zip(buenas, buenas[1:] + [None]):
                    if y != x + 1:
                        runs.append(f'{ini_:02d}:00 a {x + 1:02d}:00'); ini_ = y
                txt = 'Bien de ' + ' y de '.join(runs) + '. El resto: ' + txt
        out.append((nombre, f'{a:02d}–{b:02d} h', NIVEL_CLS[nivel], txt[:1].upper() + txt[1:]))
    return out


def porque(r, p, Td, Vd, tmax, vmax, h_ini, h_fin, ajuste_perfil=None):
    """Frases que explican la recomendación del día mirando la hora de cada tramo de la caminata.
    Td, Vd se mantienen por compatibilidad; el análisis usa los factores por hora de r['fac']."""
    tipo = p.get('tipo') if p else None
    out = []
    dia = p['dia']
    sub, baj = r['subida_h'], r['bajada_h']
    if tipo in (APTA, DUDOSA):
        s, a, v = p['salir'], p['llegar'], p['volver']
        ruta = _horas(r, dia, s, v)
        nivel, fr = _frases(r, ruta)
        if tipo == APTA:
            out.append(f'Sales a las {s:02d}:00, llegas a las {a:02d}:00 y vuelves a las {v:02d}:00: caminas en la parte más estable del día. '
                       f'En la laguna tendrás unos {p["T"]:.0f} °C y viento de {p["V"] * 3.6:.0f} km/h.')
        else:
            out.append(f'Puedes ir, pero ten cuidado durante tu caminata ({s:02d}:00 a {v:02d}:00): ' + '; y '.join(fr) + '.')
            out.append('Lleva margen de tiempo, no te demores arriba y regresa apenas cambie el clima.')
        despues = _horas(r, dia, v, h_fin)
        k_mal = next((k for k in despues if r['cod_m'][k] in (1, 2)), None)
        if k_mal is not None:
            _, fr2 = _frases(r, [k for k in despues if r['horas'][k] >= r['horas'][k_mal]])
            out.append(f"No salgas más tarde ni te demores. Desde las {r['horas'][k_mal].hour:02d}:00: " + '; y '.join(fr2) + '.')
    else:
        necesitas = sub + 1 + baj
        bl = bloques_dia(r, dia, h_ini, h_fin)
        buenos = [b for b in bl if b[2] == 'ok']
        malos = [b for b in bl if b[2] == 'rk']
        if tipo == RIESGO:
            ruta = _horas(r, dia, p['salir'], p['volver'])
            _, fr = _frases(r, ruta)
            out.append(f'Para esta laguna necesitas unas {necesitas} h (subir {sub} h, quedarte 1 h y bajar {baj} h) y ese día no hay '
                       f'{necesitas} h seguidas sin riesgo. En el mejor horario posible: ' + '; y '.join(fr) + '.' if fr else
                       f'Ese día no hay {necesitas} h seguidas con buen clima para subir, quedarte y bajar.')
        else:
            quedan = _horas(r, dia, h_ini, h_fin)
            if len(quedan) < necesitas and pd.Timestamp(dia).date() == r['horas'][0].date():
                out.append(f"Para hoy ya es tarde: son las {r['horas'][0].hour:02d}:00 y necesitas unas {necesitas} h con luz (subir {sub} h, quedarte 1 h y bajar {baj} h). "
                           'Mira los próximos días.')
            else:
                out.append(f'No alcanzan las horas de luz (de {h_ini:02d} a {h_fin:02d} h) para subir {sub} h, quedarte y bajar {baj} h.')
        if buenos and malos:
            out.append(f'{"A mediodía" if buenos[0][0] == "Mediodía" else buenos[0][0]} ({buenos[0][1]}) el clima está bien, pero no alcanza para ir y volver: '
                       f'en la {malos[0][0].lower()} ({malos[0][1]}) hay {malos[0][3][0].lower() + malos[0][3][1:]}.')
    if r.get('conf_baja'):
        out.append('Además, nuestros modelos no se ponen de acuerdo para ese día: tómalo con más cautela.')
    if ajuste_perfil:
        out.append(ajuste_perfil)
    return out


def escena(r, p, T, V, RH, iso):
    """Cómo se verá y se sentirá la laguna a la hora de llegada: lista de (icono, título, frase)."""
    s = sensacion(T, V)
    filas = [(':material/thermostat:', f'{round(T)} °C · se siente como {round(s)} °C', frase_temp(s)),
             (':material/air:', 'Viento', frase_viento(V)),
             (':material/cloud:', 'Cielo', frase_cielo(RH))]
    h = frase_hielo(iso, r['altitud'])
    if h:
        filas.append((':material/ac_unit:', 'Hielo y nieve', h))
    return filas


def que_hacer(puntos_csv, actividad, llegar, perm):
    """Ideas de qué hacer allá, a partir de lagunas.csv y de lo que contó la persona."""
    ideas = []
    if puntos_csv and not puntos_csv.lower().startswith('sin información'):
        ideas += [x.strip().rstrip('.') + '.' for x in puntos_csv.split(';') if x.strip()]
    else:
        ideas.append('No encontramos información turística de esta laguna: es una salida más técnica, mejor con guía.')
    ideas.append(f'Tendrás alrededor de {perm} h en la laguna para descansar, comer algo y tomar fotos.')
    if actividad == 'Fotografía':
        ideas.append(f'Para fotos: a las {llegar:02d}:00 la luz suele ser suave; las nubes tienden a subir con el paso de las horas.')
    if actividad == 'Camping':
        ideas.append('Si acampas, elige un lugar protegido del viento y lejos de la orilla.')
    if actividad == 'Viaje con niños':
        ideas.append('Con niños: haz paradas cortas y frecuentes, y convierte la subida en un juego de contar nevados.')
    return ideas

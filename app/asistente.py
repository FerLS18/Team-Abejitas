"""Yaku, el asistente de viaje: responde al instante con TODO lo que la app ya calculó (pronóstico de 3 km, plan de salida de
cada laguna y día, qué llevar, qué hacer, precauciones y lo que la persona contó en su perfil).

Modo por defecto: reglas en Python, sin internet ni costo. No inventa nada: cada cifra sale de decision.py, traductor.py,
consejos.py o perfil.py.
Modo IA (opcional): si hay una clave de la API de Claude en .streamlit/secrets.toml (anthropic_api_key) y el paquete
`anthropic` está instalado, Claude redacta la respuesta usando SOLO ese mismo resumen de datos. Las condiciones de salud
nunca se envían.
"""
import os
import unicodedata

import numpy as np
import pandas as pd

import consejos as C
import decision as D
import traductor as TR

NOMBRE_ASISTENTE = 'Yaku'
DIAS_SEMANA = ['lunes', 'martes', 'miercoles', 'jueves', 'viernes', 'sabado', 'domingo']
MODELO_IA = 'claude-opus-5-5'


def _n(s):
    s = unicodedata.normalize('NFKD', str(s).lower())
    return ''.join(c for c in s if not unicodedata.combining(c))


def _tiene(q, *claves):
    return any(k in q for k in claves)


def corto(nombre):
    return nombre.replace('Laguna ', '')


# ------------------------------------------------------------------ resolver laguna y día
def _laguna(q, ctx):
    for r in ctx['res']:
        k = _n(corto(r['nombre']))
        if k in q or k.split()[0] in q:
            return r, True
    return ctx['por_nombre'][ctx['sel']], False


def _dia(q, ctx):
    hoy = ctx['ref'].normalize()
    if 'pasado manana' in q:
        return (hoy + pd.Timedelta(days=2)).date()
    if 'manana' in q:
        return (hoy + pd.Timedelta(days=1)).date()
    if 'hoy' in q:
        return hoy.date()
    for i, d in enumerate(DIAS_SEMANA):
        if d in q:
            return (hoy + pd.Timedelta(days=(i - hoy.weekday()) % 7)).date()
    return None


def _plan(ctx, r):
    return D.plan_salida(r, ctx['h_ini'], ctx['h_fin'], ctx['tmax'], ctx['vmax'])


def _mejor(ctx, r):
    pl = _plan(ctx, r)
    return next((x for x in pl if x['tipo'] == 'apta'), None) or next((x for x in pl if x['tipo'] == 'dudosa'), None)


def detalle(ctx, r, dia=None):
    """Plan del día y condiciones en la laguna a la hora de llegada. dia=None -> día elegido en la app o el mejor."""
    pl = _plan(ctx, r)
    por = {x['dia']: x for x in pl}
    if dia is None and ctx.get('dia_sel') and r['nombre'] == ctx['sel']:
        dia = pd.Timestamp(ctx['dia_sel']).date()
    if dia is None:
        p = _mejor(ctx, r) or pl[0]
    else:
        p = por.get(dia)
        if p is None:
            return None
    d0 = pd.Timestamp(p['dia'])
    m = np.array([h.date() == d0.date() for h in r['horas']]) & np.asarray(r['campo'])
    if not m.any():
        m = np.array([h.date() == d0.date() for h in r['horas']])
    k0 = int(np.argmin(np.abs((r['horas'] - (d0 + pd.Timedelta(hours=p['llegar'] if p['tipo'] else 12))).total_seconds())))
    iso = ctx.get('iso')
    iso_k = float(iso[k0]) if iso is not None and np.isfinite(iso[k0]) else None
    titulo, ccls = TR.titulo(p['tipo'], r['conf_baja'])
    return dict(p=p, Td=r['Tm'][m], Vd=r['Vm'][m], RHd=r['RHm'][m], T=float(r['Tm'][k0]), V=float(r['Vm'][k0]), RH=float(r['RHm'][k0]),
                iso=iso_k, titulo=titulo, ccls=ccls, cuando=ctx['dia_txt'](p['dia']))


def _fuera(ctx):
    r = ctx['por_nombre'][ctx['sel']]
    dias = [ctx['dia_txt'](x['dia']).split(' (')[0] for x in _plan(ctx, r)]
    return _resp('Ese día queda fuera del pronóstico: por ahora tenemos ' + ', '.join(dias) + '. El pronóstico se renueva cada hora.',
                 ['¿Cuál es el mejor día para ir?', 'Compara las lagunas'])


def _horario(p, r):
    if not p['tipo']:
        return 'ese día no hay un horario con luz y buen clima para subir y bajar'
    return (f"sal a las **{p['salir']:02d}:00**, llegas a las {p['llegar']:02d}:00 ({r['subida_h']} h de subida) "
            f"y estás de vuelta a las {p['volver']:02d}:00")


def _resp(texto, sugerencias=(), accion=None):
    return dict(texto=texto, sugerencias=list(sugerencias)[:4], accion=accion)


# ------------------------------------------------------------------ respuestas
def menu(ctx):
    sel = corto(ctx['sel'])
    nombre = ctx.get('nombre')
    hola = f'¡Hola, {nombre}! ' if nombre else '¡Hola! '
    return _resp(hola + f'Soy {NOMBRE_ASISTENTE}, tu asistente de viaje en RAHU. Conozco el pronóstico de las 4 lagunas para los próximos días, '
                 'tu plan y lo que nos contaste. Pregúntame lo que quieras o toca una pregunta rápida.',
                 ['¿Cuál es el mejor día para ir?', f'¿A qué hora salgo a {sel}?', '¿Qué llevo?', 'Compara las lagunas'])


def sugerencias_inicio(ctx):
    sel = corto(ctx['sel'])
    return ['¿Cuál es el mejor día para ir?', f'¿Puedo ir a {sel} mañana?', '¿Qué llevo?', '¿Qué peligros hay?',
            f'¿Cómo estará el clima en {sel}?', 'Compara las lagunas', '¿Qué puedo hacer allá?', '¿Cómo evito el mal de altura?']


def _veredicto(ctx, r, dia):
    d = detalle(ctx, r, dia)
    if d is None:
        return _fuera(ctx)
    p = d['p']
    porq = TR.porque(r, p, d['Td'], d['Vd'], ctx['tmax'], ctx['vmax'], ctx['h_ini'], ctx['h_fin'], ctx.get('motivo_pf'))
    txt = f"**{d['titulo']}** · {r['nombre']}, {d['cuando']}.\n\n" + ' '.join(porq)
    tramos = TR.bloques_dia(r, p['dia'], ctx['h_ini'], ctx['h_fin'])
    if tramos:
        txt += '\n\n' + '\n'.join(f"- **{n} ({h}):** {f}" for n, h, _, f in tramos)
    if p['tipo'] in ('apta', 'dudosa'):
        txt += f"\n\nTu horario: {_horario(p, r)}."
    else:
        alt = _mejor(ctx, r)
        if alt and alt['dia'] != p['dia']:
            txt += f"\n\nMejor ve {ctx['dia_txt'](alt['dia'])}: {_horario(alt, r)}."
            return _resp(txt, ['¿Por qué ese día es mejor?', '¿Qué llevo?', 'Compara las lagunas'], accion=(r['nombre'], alt['dia']))
        gl, gp = D.mejor_global(ctx['res'], ctx['h_ini'], ctx['h_fin'], ctx['tmax'], ctx['vmax'])
        if gp and gp['tipo'] in ('apta', 'dudosa'):
            txt += f"\n\nOtra opción: **{gl['nombre']}**, {ctx['dia_txt'](gp['dia'])}: {_horario(gp, gl)}."
            return _resp(txt, ['¿Qué llevo?', '¿Qué peligros hay?'], accion=(gl['nombre'], gp['dia']))
    return _resp(txt, ['¿Qué llevo?', '¿Qué peligros hay?', f'¿Cómo estará el clima en {corto(r["nombre"])}?'], accion=(r['nombre'], p['dia']))


def _mejor_dia(ctx, r, explicita):
    if explicita:
        p = _mejor(ctx, r)
        if not p:
            return _resp(f"En {r['nombre']} no encontramos una salida segura en los próximos días. Vuelve a revisar mañana: el pronóstico cambia cada hora.",
                         ['Compara las lagunas'])
        t, _ = TR.titulo(p['tipo'], r['conf_baja'])
        return _resp(f"Para **{r['nombre']}**, tu mejor día es **{ctx['dia_txt'](p['dia'])}** ({t.lower().rstrip('!').lstrip('¡')}): {_horario(p, r)}.",
                     ['¿Qué llevo?', '¿Cómo estará el clima ese día?'], accion=(r['nombre'], p['dia']))
    gl, gp = D.mejor_global(ctx['res'], ctx['h_ini'], ctx['h_fin'], ctx['tmax'], ctx['vmax'])
    if not gp or gp['tipo'] not in ('apta', 'dudosa'):
        return _resp('En los próximos días ninguna laguna tiene una salida segura. El pronóstico se actualiza cada hora: vuelve a revisar mañana.',
                     ['Compara las lagunas', '¿Qué peligros hay?'])
    t, _ = TR.titulo(gp['tipo'], gl['conf_baja'])
    return _resp(f"Tu mejor opción es **{gl['nombre']}**, **{ctx['dia_txt'](gp['dia'])}** ({t.lower().rstrip('!').lstrip('¡')}): {_horario(gp, gl)}. "
                 f"La laguna está a {gl['altitud']:.0f} m.",
                 ['¿Qué llevo?', '¿Qué puedo hacer allá?', 'Compara las lagunas'], accion=(gl['nombre'], gp['dia']))


def _comparar(ctx):
    filas = []
    for r in D.orden_prioridad(ctx['res']):
        p = _mejor(ctx, r)
        if p:
            t, _ = TR.titulo(p['tipo'], r['conf_baja'])
            filas.append(f"- **{r['nombre']}** ({r['altitud']:.0f} m, {r['subida_h']} h de subida): {t.lower().lstrip('¡').rstrip('!')} "
                         f"{ctx['dia_txt'](p['dia'])}, saliendo a las {p['salir']:02d}:00.")
        else:
            filas.append(f"- **{r['nombre']}** ({r['altitud']:.0f} m): sin salida segura en los próximos días.")
    return _resp('Así se ven las lagunas en los próximos días:\n\n' + '\n'.join(filas),
                 ['¿Cuál es el mejor día para ir?', '¿Cuál es la más fácil?'])


def _facil(ctx):
    o = sorted(ctx['res'], key=lambda r: (r['subida_h'] + r['bajada_h'], r['altitud']))
    r = o[0]
    return _resp(f"La más corta es **{r['nombre']}**: {r['subida_h']} h de subida y {r['bajada_h']} h de bajada, a {r['altitud']:.0f} m. "
                 f"La más exigente es {o[-1]['nombre']} ({o[-1]['subida_h']} h de subida). Los tiempos son de agencias de Huaraz y cambian con tu ritmo.",
                 [f'¿Puedo ir a {corto(r["nombre"])} mañana?', '¿Cómo evito el mal de altura?'])


def _clima(ctx, r, dia, foco=None):
    d = detalle(ctx, r, dia)
    if d is None:
        return _fuera(ctx)
    hora = f"a las {d['p']['llegar']:02d}:00, cuando llegues" if d['p']['tipo'] else 'al mediodía'
    filas = TR.escena(r, d['p'], d['T'], d['V'], d['RH'], d['iso'])
    if foco == 'viento':
        filas = [f for f in filas if f[1] == 'Viento']
    elif foco == 'cielo':
        filas = [f for f in filas if f[1] == 'Cielo']
    elif foco == 'hielo':
        filas = [f for f in filas if f[1] == 'Hielo y nieve'] or [(None, 'Hielo y nieve', 'No pudimos estimar el nivel de congelación para ese momento.')]
    cuerpo = '\n'.join(f'- **{t}:** {fr}' for _, t, fr in filas)
    return _resp(f"En **{r['nombre']}**, {d['cuando']}, {hora}:\n\n{cuerpo}",
                 ['¿Qué llevo?', f'¿Puedo ir a {corto(r["nombre"])} {d["cuando"].split(" (")[0]}?', '¿Qué peligros hay?'],
                 accion=(r['nombre'], d['p']['dia']))


def _llevar(ctx, r, dia):
    d = detalle(ctx, r, dia)
    if d is None:
        return _fuera(ctx)
    imp = C.implementos(float(np.nanmin(d['Td'])), float(np.nanmax(d['Vd'])), float(np.nanmax(d['RHd'])), ctx['vmax'])
    items = list(ctx['aj']['llevar']) + [t for _, it in imp for t, _ in it]
    return _resp(f"Para {r['nombre']}, {d['cuando']}, con {np.nanmin(d['Td']):.0f} a {np.nanmax(d['Td']):.0f} °C en la laguna, lleva:\n\n"
                 + '\n'.join(f'- {x}' for x in items[:11]),
                 ['¿Qué peligros hay?', '¿Qué puedo hacer allá?', '¿Cómo evito el mal de altura?'], accion=(r['nombre'], d['p']['dia']))


def _hacer(ctx, r):
    fila = next((l for l in ctx['lagunas'] if l['nombre'] == r['nombre']), {})
    d = detalle(ctx, r, None)
    llegar = d['p']['llegar'] if d and d['p']['tipo'] else 9
    ideas = TR.que_hacer(fila.get('puntos'), ctx['pf']['act'], llegar, D.PERMANENCIA_H) + list(ctx['aj']['expl'])
    return _resp(f"En **{r['nombre']}** puedes:\n\n" + '\n'.join(f'- {x}' for x in ideas),
                 ['¿Qué llevo?', '¿Cuál es el mejor día para ir?'], accion=(r['nombre'], d['p']['dia']) if d else None)


def _precauciones(ctx, r, dia):
    d = detalle(ctx, r, dia)
    if d is None:
        return _fuera(ctx)
    fijas, dinam = C.precauciones(r, d['p'], ctx['tmax'], ctx['vmax'], _plan(ctx, r), '')
    items = [f'**{x}**' for x in dinam] + list(ctx['aj']['prec']) + [t for t, _ in fijas]
    return _resp(f"Precauciones para {r['nombre']} {d['cuando']}:\n\n" + '\n'.join(f'- {x}' for x in items)
                 + '\n\nEsta guía no predice aluviones: las alertas oficiales las dan el IGP y el CENMGEM.',
                 ['¿Cómo evito el mal de altura?', '¿Qué llevo?'])


def _altura(ctx, r):
    menos = (1 - np.exp(-r['altitud'] / 7990.0)) * 100      # atmósfera estándar, escala de altura de ~8 km
    txt = (f"{r['nombre']} está a {r['altitud']:.0f} m: en cada respiración hay cerca de {menos:.0f} % menos oxígeno que a nivel del mar. "
           'Para evitar el mal de altura (soroche):\n\n'
           '- Pasa 1 o 2 noches en Huaraz (3 050 m) antes de subir.\n'
           '- Camina despacio, toma mucha agua y come liviano.\n'
           '- Evita el alcohol la noche anterior.\n'
           '- Si sientes dolor de cabeza fuerte, náuseas, mareo o falta de aire: **para y baja**. Bajar es lo que más ayuda.')
    if ctx['pf']['exp'] == 'Primera vez en altura':
        txt += '\n\nComo es tu primera vez sobre 4 000 m, empieza por la laguna con menos subida.'
    if ctx['pf']['conds']:
        txt += '\n\nPor lo que nos contaste de tu salud, consulta a tu médico antes de subir. Esta guía no es consejo médico.'
    return _resp(txt, ['¿Cuál es la más fácil?', '¿Qué llevo?'])


def _confianza(ctx, r):
    if r['sigma_med'] == 0:
        t = (f"Para {r['nombre']} usamos un solo modelo de 3 km, así que no podemos medir cuánto duda. Por eso dejamos un margen "
             'de seguridad de 0,5 °C en el límite de deshielo. Vuelve a mirar la noche antes de salir.')
    elif r['conf_baja']:
        t = f"Para {r['nombre']} la confianza es **baja**: nuestros modelos no se ponen de acuerdo (diferencia típica de {r['sigma_med']:.1f} °C). Vuelve a mirar la noche antes."
    else:
        t = f"Para {r['nombre']} la confianza es **buena**: nuestros modelos coinciden (diferencia típica de {r['sigma_med']:.1f} °C)."
    return _resp(t + ' El pronóstico se actualiza cada hora y afina el clima a cuadros de 3 km, donde sí se notan las quebradas.',
                 ['¿Cuál es el mejor día para ir?'])


def _ruta(ctx, r):
    fila = next((l for l in ctx['lagunas'] if l['nombre'] == r['nombre']), {})
    fuente = fila.get('fuente_tiempos') or 'agencias de turismo de Huaraz'
    return _resp(f"A **{r['nombre']}** son unas **{r['subida_h']} h de subida** y {r['bajada_h']} h de bajada, y te quedas cerca de {D.PERMANENCIA_H} h arriba. "
                 f"Fuente: {fuente}. Si no conoces la ruta, ve con una agencia o guía autorizado.",
                 [f'¿A qué hora salgo a {corto(r["nombre"])}?', '¿Qué llevo?'])


def _app(q):
    if _tiene(q, 'pdf', 'sin conexion', 'offline', 'descarg'):
        t = 'En **Mi plan**, baja a «Llévalo contigo» y toca **PDF para llevar sin conexión**. Ahí va tu horario, qué llevar y las precauciones.'
    elif _tiene(q, 'whatsapp', 'compart', 'familia'):
        t = 'En **Mi plan**, toca **Compartir** y luego **Enviar por WhatsApp**: el mensaje ya trae tu horario y qué llevas.'
    elif _tiene(q, 'aviso', 'alerta', 'notific'):
        t = 'En **Mi plan**, toca **Avisos** y deja tu correo o WhatsApp: te avisaremos si cambia el pronóstico de esa laguna.'
    else:
        t = ('En **Mi plan**, toca **Guardar en mi diario**. En **Mi diario** verás el resumen de lo que elegiste, podrás bajar el PDF '
             'y contarnos cómo te fue. Con tu código de viajero (en tu perfil) lo recuperas en otro equipo.')
    return _resp(t, ['¿Cuál es el mejor día para ir?', '¿Qué llevo?'])


def _ninos(ctx, r):
    o = sorted(ctx['res'], key=lambda x: x['subida_h'] + x['bajada_h'])[0]
    return _resp('Con niños: ritmo lento, pausas cada 45 minutos, abrigo y comida extra, y vuelve una hora antes de lo planeado. '
                 f"La ruta más corta es **{o['nombre']}** ({o['subida_h']} h de subida). Que nunca se acerquen solos a la orilla: el agua de deshielo es helada.",
                 [f'¿Puedo ir a {corto(o["nombre"])} mañana?', '¿Qué llevo?'])


def _emergencia():
    tels = '\n'.join(f"- **{c['nombre']}: {c['tel']}**. {c['para']}" for c in C.CONTACTOS)
    pasos = '\n'.join(f'{i + 1}. {p}' for i, p in enumerate(C.SI_ACCIDENTE))
    return _resp(f'**Si es una emergencia, llama ya:**\n\n{tels}\n\n**Si hay un accidente:**\n\n{pasos}\n\n{C.SENALES_GRAVES}',
                 ['Me duele la cabeza', 'Tengo frío y no traje abrigo', '¿Qué peligros hay?'])


_CLAVES_REMEDIO = [
    (('duele la cabeza', 'dolor de cabeza', 'mareo', 'mareado', 'nausea', 'me siento mal', 'soroche'), 0),
    (('frio', 'no traje abrigo', 'olvide el abrigo', 'olvide la casaca', 'me congelo', 'temblando'), 1),
    (('bloqueador', 'protector solar', 'lentes', 'gafas', 'quemadura', 'me queme', 'mucho sol', 'el sol'), 2),
    (('sin agua', 'sed', 'debil', 'deshidrat', 'suero'), 3),
    (('ampolla',), 4),
    (('torci', 'tobillo', 'esguince', 'pie hinchado'), 5),
    (('tormenta', 'granizo', 'rayo', 'relampago'), 6),
    (('perdi', 'separe', 'separado', 'extravi'), 7),
]
_PIDE_REMEDIO = ('me siento', 'me duele', 'dolor', 'olvide', 'no traje', 'no lleve', 'me falta', 'me quede sin', 'que hago', 'tengo',
                 'ampolla', 'torci', 'me queme', 'mareo', 'mareado', 'nausea', 'me perdi', 'me separe', 'tormenta', 'granizo', 'rayo', 'casero')


def _remedio(q):
    """Qué hacer con lo que tengas a mano si te sientes mal o te olvidaste algo. None si la pregunta no es de este tipo."""
    if not _tiene(q, *_PIDE_REMEDIO):
        return None
    for claves, i in _CLAVES_REMEDIO:
        if _tiene(q, *claves):
            rem = C.REMEDIOS[i]
            return _resp(f"**{rem['titulo']}.** {rem['por']}\n\n{C.SENALES_GRAVES}\n\n*{C.AVISO_REMEDIOS}*",
                         ['Números de emergencia', '¿Qué llevo?', 'Tengo frío y no traje abrigo' if i == 0 else 'Me duele la cabeza'])
    return None


def responder(pregunta, ctx):
    """Respuesta inmediata (sin IA): dict(texto, sugerencias, accion=(laguna, dia) | None)."""
    q = _n(pregunta).strip()
    if not q:
        return menu(ctx)
    if _tiene(q, 'emergencia', 'accidente', 'auxilio', 'rescate', 'socorro', 'numero', 'telefono', 'a quien llamo', 'herido', 'ambulancia', 'policia'):
        return _emergencia()
    rem = _remedio(q)
    if rem is not None:
        return rem
    r, explicita = _laguna(q, ctx)
    dia = _dia(q, ctx)
    if _tiene(q, 'hola', 'buenas', 'ayuda', 'que puedes', 'quien eres', 'que sabes'):
        return menu(ctx)
    if _tiene(q, 'por que', 'porque', 'motivo', 'razon'):
        return _veredicto(ctx, r, dia)
    if _tiene(q, 'compar', 'todas las lagunas', 'cual laguna', 'que laguna', 'cual me recomiendas'):
        return _comparar(ctx)
    if _tiene(q, 'facil', 'corta', 'menos subida', 'mas cerca', 'sencilla'):
        return _facil(ctx)
    if _tiene(q, 'llev', 'ropa', 'mochila', 'abrig', 'equipo', 'ponerme', 'visto', 'vestir'):
        return _llevar(ctx, r, dia)
    if _tiene(q, 'nino', 'hijo', 'hija', 'bebe', 'familia con'):
        return _ninos(ctx, r)
    if _tiene(q, 'soroche', 'mal de altura', 'altura', 'mareo', 'aclimat', 'oxigeno'):
        return _altura(ctx, r)
    if _tiene(q, 'pdf', 'diario', 'guardar', 'compart', 'whatsapp', 'aviso', 'sin conexion', 'offline', 'descarg'):
        return _app(q)
    if _tiene(q, 'mejor dia', 'que dia', 'cuando voy', 'cuando ir', 'cuando me conviene', 'mejor opcion', 'mejor laguna', 'mejor momento', 'recomiendas'):
        return _mejor_dia(ctx, r, explicita)
    if _tiene(q, 'que hora', 'hora de', 'hora salgo', 'salir', 'salgo', 'madrug', 'horario', 'temprano'):
        d = detalle(ctx, r, dia)
        if d is None:
            return _fuera(ctx)
        t = f"{r['nombre']}, {d['cuando']}: {_horario(d['p'], r)}."
        if d['p']['tipo'] in ('riesgo', None):
            return _veredicto(ctx, r, d['p']['dia'])
        return _resp(f"**{d['titulo']}** {t}", ['¿Qué llevo?', '¿Qué peligros hay?'], accion=(r['nombre'], d['p']['dia']))
    if _tiene(q, 'puedo ir', 'conviene', 'es seguro', 'vale la pena', 'debo ir', 'voy ', 'ir a', 'ir hoy', 'ir manana'):
        return _veredicto(ctx, r, dia)
    if _tiene(q, 'peligr', 'precauc', 'riesgo', 'cuidado', 'segur', 'aluvion', 'accidente'):
        return _precauciones(ctx, r, dia)
    if _tiene(q, 'confia', 'acierta', 'exacto', 'preciso', 'modelo'):
        return _confianza(ctx, r)
    if _tiene(q, 'viento', 'ventoso'):
        return _clima(ctx, r, dia, 'viento')
    if _tiene(q, 'nube', 'nevado', 'cielo', 'vista', 'despejado', 'lluvia', 'llover', 'niebla', 'huascaran'):
        return _clima(ctx, r, dia, 'cielo')
    if _tiene(q, 'hielo', 'nieve', 'congel', 'escarcha', 'glaciar'):
        return _clima(ctx, r, dia, 'hielo')
    if _tiene(q, 'clima', 'tiempo', 'temperatura', 'frio', 'calor', 'grados', 'como estara', 'pronostico'):
        return _clima(ctx, r, dia)
    if _tiene(q, 'hacer', 'explor', 'foto', 'visitar', 'conocer', 'actividad', 'ver '):
        return _hacer(ctx, r)
    if _tiene(q, 'llegar', 'subida', 'bajada', 'cuanto dura', 'cuanto tiempo', 'distancia', 'camin', 'ruta', 'sendero'):
        return _ruta(ctx, r)
    if explicita or dia is not None:
        return _veredicto(ctx, r, dia)
    out = _veredicto(ctx, r, dia)
    out['texto'] = ('No estoy seguro de haber entendido, así que te cuento lo más importante de tu plan:\n\n' + out['texto'])
    out['sugerencias'] = ['¿Cuál es el mejor día para ir?', '¿Qué llevo?', 'Compara las lagunas', '¿Qué peligros hay?']
    return out


# ------------------------------------------------------------------ modo IA opcional (Claude)
def resumen_datos(ctx):
    """Todo lo que sabe el asistente, en texto, para darle contexto a Claude. Sin condiciones de salud."""
    pf = ctx['pf']
    L = [f"Fecha y hora del pronóstico (Lima): {ctx['ref']:%Y-%m-%d %H:%M}.",
         f"Criterios: deshielo con cuidado desde {ctx['tmax']:.1f} °C y fuerte desde {ctx['tmax'] + D.DESHIELO_FUERTE:.1f} °C en la laguna; humedad desde {D.RH_NUBES:.0f} % (nubes) y {D.RH_LLUVIA:.0f} % (niebla, lluvia o nieve probable); "
         f"viento hasta {ctx['vmax'] * 3.6:.0f} km/h; caminar entre {ctx['h_ini']} y {ctx['h_fin']} h.",
         f"Perfil del viajero: nombre={pf.get('nombre') or 'no indicado'}; edad={pf['edad']}; experiencia={pf['exp']}; actividad={pf['act']}; "
         f"acompañantes={pf.get('acomp')}; indicó cuidados de salud={'sí' if pf['conds'] else 'no'}.",
         f"Laguna y día que mira ahora en la app: {ctx['sel']}, {ctx.get('dia_sel') or 'sin día'}."]
    for r in ctx['res']:
        L.append(f"\n## {r['nombre']} ({r['altitud']:.0f} m; {r['subida_h']} h de subida, {r['bajada_h']} h de bajada; confianza {'baja' if r['conf_baja'] else 'buena'})")
        fila = next((l for l in ctx['lagunas'] if l['nombre'] == r['nombre']), {})
        if fila.get('puntos'):
            L.append(f"Qué ver: {fila['puntos']}")
        for p in _plan(ctx, r):
            d = detalle(ctx, r, p['dia'])
            if d is None:
                continue
            L.append(f"- {d['cuando']}: {d['titulo']} " + (f"(salir {p['salir']:02d}:00, llegar {p['llegar']:02d}:00, volver {p['volver']:02d}:00)" if p['tipo'] in ('apta', 'dudosa') else '')
                     + f"; a la llegada {d['T']:.0f} °C, viento {d['V'] * 3.6:.0f} km/h, humedad {d['RH']:.0f} %"
                     + (f", nivel de congelación {d['iso']:.0f} m" if d['iso'] else ''))
    return '\n'.join(L)


SISTEMA_IA = (
    'Eres Yaku, el asistente de viaje de RAHU, una app que ayuda a turistas a visitar lagunas glaciares de la Cordillera Blanca (Huaraz, Perú). '
    'Hablas en español, de tú, con calidez y en pocas líneas (máximo unas 120 palabras), con viñetas si ayudan. '
    'Usa SOLO los datos del bloque <datos>: no inventes cifras, horarios ni lugares. Si algo no está en los datos, dilo y sugiere preguntar a SERNANP o a una agencia autorizada. '
    'Prioriza la seguridad: si el consejo es «Mejor otro día», no animes a ir. No das consejo médico: ante dudas de salud, recomienda consultar a un médico. '
    'Recuerda, si viene al caso, que la app no predice aluviones y que las alertas oficiales las emiten el IGP y el CENMGEM.')


def ia_disponible(clave):
    if not clave:
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def responder_ia(pregunta, ctx, historial, clave):
    """Respuesta redactada por Claude con los mismos datos. Si algo falla, devuelve la respuesta por reglas."""
    base = responder(pregunta, ctx)
    try:
        import anthropic
        cliente = anthropic.Anthropic(api_key=clave, timeout=40.0)
        msgs = [{'role': 'user' if rol == 'user' else 'assistant', 'content': txt} for rol, txt in historial[-6:]]
        msgs.append({'role': 'user', 'content': f"<datos>\n{resumen_datos(ctx)}\n</datos>\n\n<respuesta_calculada>\n{base['texto']}\n</respuesta_calculada>\n\n"
                                                 f"Pregunta del viajero: {pregunta}"})
        r = cliente.beta.messages.create(model=MODELO_IA, max_tokens=1024, system=SISTEMA_IA, messages=msgs,
                                         output_config={'effort': 'low'},
                                         betas=['server-side-fallback-2026-07-01'], fallbacks='default')
        if r.stop_reason == 'refusal':
            return base
        texto = ''.join(b.text for b in r.content if b.type == 'text').strip()
        if texto:
            base = dict(base, texto=texto)
    except Exception:          # sin conexión, clave inválida, límite de uso…: la respuesta por reglas siempre está
        pass
    return base

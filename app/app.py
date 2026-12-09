"""RAHU — guía para turistas que visitan lagunas de la Cordillera Blanca (Áncash, Perú).

Usa el MISMO modelo que generó el envío a Kaggle (GFS 27 km -> mapas WRF-like de 3 km) con el GFS actual de Open-Meteo,
y lo traduce a un consejo personal: si conviene ir, por qué, cómo se verá la laguna, qué llevar y qué cuidar.
Ejecutar:  streamlit run app.py
"""
import html
import json
import base64
import os
import sys
import urllib.parse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import importlib

import decision as D
importlib.reload(D)          # Streamlit no recarga los módulos importados: así siempre se usa el decision.py nuevo
import consejos as C
import contacto
import db
import indicadores as ind
import modelo
import pdf_plan
import perfil as PF
import traductor as TR
import ilustracion as IL
import asistente as AS
import diario as DI
for _m in (db, contacto, pdf_plan, C, PF, TR, IL, AS, DI):     # así un servidor ya abierto usa siempre la versión nueva de cada módulo
    importlib.reload(_m)

MODELS = os.path.join(os.path.dirname(DIR), 'models')    # models/ está en la raíz del repositorio
HORAS = 72
AVISO = 'Pronóstico de apoyo. No predice aluviones. Las alertas oficiales las emiten el IGP y el CENMGEM.'
MODULOS = ['Mi plan', '¿Qué día voy?', 'Mi diario', 'Cómo funciona']
_LOGO_RAHU = ('<svg xmlns="http://www.w3.org/2000/svg" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="1.9" '
              'stroke-linecap="round" stroke-linejoin="round"><path d="M2 20l7-12 4 6 3-4 6 10z"/><path d="M7.6 10.4l1.4-2.4 1.6 2.4"/></svg>')
MARCA_RAHU = (f'<div class="marca"><div class="m-logo"><img alt="" width="26" height="26" src="data:image/svg+xml;base64,{base64.b64encode(_LOGO_RAHU.encode()).decode()}"></div>'
              '<div><div class="m-t">RAHU</div><div class="m-s">Tu guía de lagunas glaciares · Cordillera Blanca, Huaraz</div></div></div>')
QUE_ES_RAHU = """**RAHU** quiere decir **nevado** o **glaciar** en el quechua de Áncash: así se llama en Huaraz a las montañas de hielo
que alimentan las lagunas turquesa de la Cordillera Blanca.

**¿Qué hace?** Es tu guía para visitar esas lagunas sin sorpresas. Mira el clima **de cada laguna a 3 km de detalle**, con un
modelo de inteligencia artificial entrenado para la cordillera. La app del clima del celular mira zonas de 27 km que mezclan
el valle con los nevados.

**¿Qué te dice?**
- si conviene ir y **qué día**;
- **a qué hora salir** de Huaraz;
- **por qué**: deshielo, lluvia, viento y frío;
- **qué llevar** y qué cuidados tener, según tu perfil.

**Además:** una guía en PDF para llevar sin señal, tu **pasaporte de lagunas** con sellos y postales, y **Yaku**, que
responde tus dudas.

*RAHU apoya tu planificación. No reemplaza los avisos oficiales de SENAMHI, INDECI, INAIGEM ni SERNANP.*"""
ICONOS = {'Mi plan': ':material/hiking:', '¿Qué día voy?': ':material/calendar_month:', 'Mi diario': ':material/menu_book:', 'Cómo funciona': ':material/science:'}
COL = {D.APTO: '#2E9E6B', D.DUDOSO: '#D9A02B', D.NO_APTO: '#C8553D', D.FUERA: '#D9E1E7'}
CLASE = {D.APTO: 'apto', D.DUDOSO: 'dudoso', D.NO_APTO: 'noapto', D.FUERA: 'fuera'}
NOM_CORTO = {D.APTO: 'Bien', D.DUDOSO: 'Con cuidado', D.NO_APTO: 'Mejor no', D.FUERA: 'De noche'}
MAPA_LON = (-77.90, -77.00); MAPA_LAT = (-9.52, -8.72)     # encuadre que muestra las cuatro lagunas
AZUL, PIZARRA = '#14587A', '#0B2A3D'
SECRETS = getattr(st, 'secrets', None)


def _clave_ia():
    """Clave de la API de Claude para el modo IA opcional del asistente (si no hay, el asistente responde por reglas)."""
    try:
        k = SECRETS.get('anthropic_api_key') if SECRETS is not None else None
    except Exception:
        k = None
    return k or os.environ.get('ANTHROPIC_API_KEY')

st.set_page_config(page_title='RAHU · tu guía de lagunas glaciares', page_icon=':material/landscape:', layout='wide', initial_sidebar_state='collapsed')
with open(os.path.join(DIR, 'style.css'), encoding='utf-8') as f:
    st.html(f'<style>{f.read()}</style>')


def es_movil():
    try:
        ua = st.context.headers.get('User-Agent', '')
    except Exception:
        return False
    return any(k in ua for k in ('Mobile', 'Android', 'iPhone', 'iPad'))


def esc(t):
    return html.escape(str(t))


# ====================================================================== datos
@st.cache_resource
def cargar_modelo():
    return modelo.cargar(MODELS)


@st.cache_data
def cargar_demo():
    d = np.load(os.path.join(MODELS, 'demo_gfs.npz'))
    return d['X'], d['t'].astype(str)


@st.cache_data(ttl=3600, show_spinner=False)
def gfs_en_vivo():
    import openmeteo
    M = cargar_modelo()
    X, t = openmeteo.descargar(M['glat'], M['glon'])
    try:                                                      # respaldo: la última descarga buena queda en disco
        np.savez_compressed(ULTIMO_GFS, X=X, t=np.asarray(t).astype(str))
    except Exception:
        pass
    return X, t


ULTIMO_GFS = os.path.join(MODELS, 'ultimo_gfs.npz')


def gfs_guardado():
    """Si Open-Meteo falla, usa la última descarga guardada mientras aún cubra al menos 24 h hacia adelante."""
    if not os.path.exists(ULTIMO_GFS):
        return None
    d = np.load(ULTIMO_GFS)
    X, t = d['X'], d['t'].astype(str)
    ahora = pd.Timestamp.now(tz='UTC').floor('h').tz_localize(None)
    futuras = (pd.to_datetime(t, format='%Y%m%d%H') >= ahora).sum()
    return (X, t) if futuras >= 24 else None


@st.cache_data(show_spinner=False)
def calcular(X, t, ini, fin):
    M = cargar_modelo()
    return modelo.predecir_con_dispersion(M, X, t, np.arange(ini, fin))


def ventana(t, es_demo):
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    if es_demo:
        ini = 6
    else:
        ahora = pd.Timestamp.now(tz='UTC').floor('h').tz_localize(None)
        c = np.where(ts >= ahora)[0]
        ini = int(c[0]) if len(c) else 0
    fin = min(ini + HORAS, len(ts))
    return ini, fin, (ts[ini:fin] - pd.Timedelta(hours=5))      # hora de Lima


def fecha_corta(ts):
    return f"{ts.day:02d} {D.MESES[ts.month - 1]} {ts.year} · {ts.strftime('%H:%M')}"


@st.cache_data(show_spinner=False)
def foto_laguna(nombre):
    return IL.foto(nombre)


LAGUNAS = D.cargar_lagunas(os.path.join(DIR, 'lagunas.csv'))
NOMBRES_LAG = [l['nombre'] for l in LAGUNAS]

# ====================================================================== estado
for k, v in (('tdesh', 3.0), ('vmax', 9.0), ('hor', (5, 17)), ('sel_p', None), ('chat', []), ('fuente', 'Open-Meteo en vivo'),
             ('viajes_sesion', []), ('recuerdos_sesion', []), ('postales', {}), ('modulo', MODULOS[0])):
    st.session_state.setdefault(k, v)
for k in ('tdesh', 'vmax', 'hor'):                            # los controles viven en un desplegable: se guarda su valor
    st.session_state[k] = st.session_state.get('w_' + k, st.session_state[k])

with st.sidebar:
    st.html("""<div class="brand"><div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1F6F91" stroke-width="1.8"
    stroke-linecap="round" stroke-linejoin="round"><path d="M3 20l6-11 4 6 3-4 5 9z"/></svg></div>
    <div><div class="t1">RAHU</div><div class="t2">Cordillera Blanca · Huaraz</div></div></div>""")
    with st.expander('Datos del pronóstico', icon=':material/cloud_download:'):
        st.radio('Fuente', ['Open-Meteo en vivo', 'Demostración (guardados)'], key='fuente')
        if st.button('Actualizar ahora', icon=':material/refresh:'):
            st.cache_data.clear(); st.rerun()
    st.caption('Horas en UTC−5 (Lima).')


# ====================================================================== RECORDAR AL VIAJERO (código en la dirección de la página)
def _cargar_perfil(cod):
    """Carga el perfil guardado bajo `cod` en session_state. Devuelve True si lo encontró."""
    cod = (cod or '').strip().upper()
    if not cod:
        return False
    dfv, _ = db.leer('viajeros', SECRETS)
    if dfv is None or not len(dfv) or 'codigo' not in dfv:
        return False
    f = dfv[dfv['codigo'].astype(str).str.upper() == cod]
    if not len(f):
        return False
    f = f.iloc[-1]; ss = st.session_state
    ss['w_codigo'] = cod
    ss['w_pf_edad'] = f.get('edad_rango') if f.get('edad_rango') in PF.EDADES else PF.SIN
    ss['w_pf_exp'] = f.get('experiencia') if f.get('experiencia') in PF.EXPER else PF.SIN
    ss['w_pf_act'] = f.get('actividad') if f.get('actividad') in PF.ACTIV else PF.SIN
    ss['w_pf_acomp'] = f.get('acompanantes') if f.get('acompanantes') in PF.ACOMP else PF.SIN
    if isinstance(f.get('nombre'), str):
        ss['w_pf_nombre'] = f.get('nombre')
    if f.get('laguna_interes') in NOMBRES_LAG and not ss.get('sel_p'):
        ss['sel_p'] = f.get('laguna_interes')
    return True


def _recordar(cod=None, invitado=False):
    """Deja el código en la URL: al recargar o volver con el enlace guardado, la app te reconoce."""
    st.query_params.clear()
    if cod:
        st.query_params['viajero'] = cod
    elif invitado:
        st.query_params['invitado'] = '1'


if not st.session_state.get('registro_ok'):
    _qp_cod = st.query_params.get('viajero')
    if _qp_cod and _cargar_perfil(_qp_cod):
        st.session_state['registro_ok'] = True
        st.session_state['_elegir_mejor_laguna'] = not st.session_state.get('sel_p')
        st.session_state['_toast'] = f"¡Hola de nuevo{', ' + st.session_state['w_pf_nombre'] if st.session_state.get('w_pf_nombre') else ''}!"
    elif st.query_params.get('invitado'):
        st.session_state['registro_ok'] = True
        st.session_state['_elegir_mejor_laguna'] = True


# ====================================================================== REGISTRO PERSONALIZADO (primera visita)
def _cb_registro():
    ss = st.session_state
    ss['w_pf_nombre'] = (ss.get('f_nombre') or '').strip()[:40]
    ss['w_pf_edad'] = ss.get('f_edad') or PF.SIN
    ss['w_pf_exp'] = ss.get('f_exp') or PF.SIN
    ss['w_pf_acomp'] = ss.get('f_acomp') or PF.SIN
    ss['w_pf_act'] = ss.get('f_act') or PF.SIN
    ss['w_pf_conds'] = list(ss.get('f_conds') or [])
    if ss.get('f_laguna') in NOMBRES_LAG:
        ss['sel_p'] = ss['f_laguna']
        ss['_elegir_mejor_laguna'] = False
    else:
        ss['_elegir_mejor_laguna'] = True
    ss['_dia_pref'] = {'Hoy': 0, 'Mañana': 1, 'Pasado mañana': 2}.get(ss.get('f_cuando'))
    ss['_dia_mejor'] = ss['_dia_pref'] is None
    ss['w_codigo'] = PF.nuevo_codigo()
    donde = db.insertar('viajeros', dict(codigo=ss['w_codigo'], edad_rango=ss['w_pf_edad'], experiencia=ss['w_pf_exp'], actividad=ss['w_pf_act'],
                                         nombre=ss['w_pf_nombre'] or None, laguna_interes=ss.get('f_laguna'), acompanantes=ss['w_pf_acomp']),
                        SECRETS, opcionales=('nombre', 'laguna_interes', 'acompanantes'))
    ss['_pf_msg'] = f"Tu código de viajero es {ss['w_codigo']}. Anótalo: con él recuperas tu diario en otro equipo." + ('' if donde == 'supabase' else ' (Se guardó en este equipo.)')
    ss['_toast'] = f"¡Listo{', ' + ss['w_pf_nombre'] if ss['w_pf_nombre'] else ''}! Armamos tu plan."
    ss['registro_ok'] = True
    _recordar(ss['w_codigo'])


def _cb_sin_registro():
    st.session_state['registro_ok'] = True
    st.session_state['_elegir_mejor_laguna'] = True
    _recordar(invitado=True)


def _cb_entrar_codigo():
    ss = st.session_state
    if _cargar_perfil(ss.get('f_cod_entrar')):
        ss['registro_ok'] = True
        ss['_elegir_mejor_laguna'] = not ss.get('sel_p')
        ss['_toast'] = f"¡Hola de nuevo{', ' + ss['w_pf_nombre'] if ss.get('w_pf_nombre') else ''}!"
        _recordar(ss['w_codigo'])
    else:
        ss['_entrar_msg'] = 'No encontramos ese código. Revisa que esté bien escrito (ej.: ABEJA-7K2QX).'


if not st.session_state.get('registro_ok'):
    with st.container(key='onb'):
        _src, _cred = foto_laguna('Laguna Parón')
        _fondo = f'<img class="onb-foto" src="{_src}" alt="Laguna Parón, de agua turquesa, en la Cordillera Blanca">' if _src else IL.escena_svg('Laguna Parón', 'ok', 6, 2, 55, 9, uid='onb')
        st.html(f'''<div class="onb-hero">{_fondo}<div class="onb-sh"></div><div class="onb-in">
        <div class="onb-marca"><span class="rahu">RAHU</span><span class="rahu-sig">«nevado» en quechua de Áncash</span></div>
        <div class="onb-k">{IL.icono('gota', 15)} Tu guía de lagunas de la Cordillera Blanca</div>
        <h1>Hola, cuéntanos de tu viaje</h1>
        <p>Con tus respuestas te diremos si te conviene ir, por qué, a qué hora salir, cómo se verá la laguna y qué llevar.
        Toma menos de un minuto.</p></div>{f'<div class="cred">{_cred}</div>' if _cred else ''}</div>''')
        with st.form('registro', border=False):
            st.text_input('¿Cómo te llamas?', key='f_nombre', placeholder='Tu nombre (opcional)', max_chars=40)
            a, b = st.columns(2)
            a.selectbox('¿Qué laguna quieres visitar?', ['Aún no lo sé'] + NOMBRES_LAG, key='f_laguna')
            b.selectbox('¿Con quién vas?', PF.ACOMP, key='f_acomp')
            st.segmented_control('¿Cuándo piensas ir?', ['Hoy', 'Mañana', 'Pasado mañana', 'El mejor día'], default='El mejor día', key='f_cuando')
            c, d = st.columns(2)
            c.selectbox('¿Qué edad tienes?', PF.EDADES, key='f_edad')
            d.selectbox('¿Has estado antes sobre 4 000 m?', PF.EXPER, key='f_exp')
            st.segmented_control('¿Qué te gustaría hacer allá?', PF.ACTIV[1:], key='f_act')
            st.multiselect('¿Hay algún cuidado de salud que debamos tener en cuenta?', PF.CONDS, key='f_conds', placeholder='Ninguno',
                           help='No guardamos esta respuesta: solo la usamos mientras tengas la página abierta. Esta guía no es consejo médico.')
            st.form_submit_button('Armar mi plan', type='primary', icon=':material/arrow_forward:', on_click=_cb_registro, width='stretch')
        st.button('Prefiero verlo sin registrarme', type='tertiary', on_click=_cb_sin_registro, key='b_sin_reg')
        with st.expander('¿Ya te registraste antes? Entra con tu código de viajero', icon=':material/key:'):
            with st.container(horizontal=True, vertical_alignment='bottom'):
                st.text_input('Tu código', key='f_cod_entrar', placeholder='Ej.: ABEJA-7K2QX')
                st.button('Entrar', on_click=_cb_entrar_codigo, type='primary', key='b_entrar')
            if st.session_state.get('_entrar_msg'):
                st.warning(st.session_state.pop('_entrar_msg'))
        st.caption('Te daremos un código de viajero para guardar tu diario. Tu nombre y tus respuestas sirven solo para personalizar los consejos.')
    st.stop()

if st.session_state.get('_toast'):
    st.toast(st.session_state.pop('_toast'), icon=':material/celebration:')

# ====================================================================== carga del pronóstico
PANTALLA_CARGA = '''<div class="cargando"><svg viewBox="0 0 120 60" width="150" aria-hidden="true"><polygon class="m1" points="0,60 30,20 48,40 70,8 100,46 120,60"/>
<polygon class="m2" points="0,60 22,34 40,50 62,28 90,52 120,60"/></svg>
<div class="c1">Preparando tu plan</div>
<div class="c2">Estamos mirando el clima de la Cordillera Blanca a 3 km de detalle. La primera vez tarda unos segundos.</div><div class="barra"><i></i></div></div>'''
carga = st.empty()
carga.html(PANTALLA_CARGA)
aviso_fuente = None
if st.session_state['fuente'].startswith('Open-Meteo'):
    try:
        res_ = gfs_en_vivo()
        X, t = res_[0], res_[1]
        origen = res_[2] if len(res_) > 2 else 'en vivo'
        es_demo = False
    except Exception as e:                                    # sin internet o límite de llamadas
        guardado = gfs_guardado()
        if guardado is not None:
            X, t = guardado; origen = 'última descarga guardada'; es_demo = False
        else:
            X, t = cargar_demo(); origen = 'demostración'; es_demo = True
        aviso_fuente = f'{type(e).__name__}: {str(e)[:140]}'
else:
    X, t = cargar_demo(); origen = 'demostración'; es_demo = True

M = cargar_modelo()
ini, fin, horas_lima = ventana(t, es_demo)
P, S = calcular(X, t, ini, fin)
carga.empty()
idx = np.arange(ini, fin)
ref = horas_lima[0]
tmax, vmax = st.session_state['tdesh'], st.session_state['vmax']      # tmax: desde qué temperatura hay deshielo en la laguna
PF_ = PF.desde_estado(st.session_state); AJ = PF.ajustes(PF_); PF_ACTIVO = PF.activo(PF_)
vmax = max(3.0, vmax + AJ['dvmax'])
MOTIVO_PF = PF.motivo_ajuste(PF_, AJ['dvmax'], vmax)
h_ini, h_fin = st.session_state['hor']
RES = [D.analizar_laguna(l, P, S, X, M['glat'], M['glon'], M['wlat'], M['wlon'], horas_lima, idx, tmax, vmax, h_ini, h_fin) for l in LAGUNAS]
POR_NOMBRE = {r['nombre']: r for r in RES}
ORDEN = D.orden_prioridad(RES)
ISO, ISO_R2 = ind.isoterma_cero(P, M['dem'])
ETIQUETA_ORIGEN = {'en vivo': 'Pronóstico en vivo', 'caché': 'Pronóstico reciente', 'última descarga guardada': 'Último pronóstico guardado', 'demostración': 'Datos de demostración'}.get(origen, 'Pronóstico antiguo')
NOMBRE = PF_['nombre']

if st.session_state.pop('_elegir_mejor_laguna', False) or st.session_state['sel_p'] not in POR_NOMBRE:
    _gl, _gp = D.mejor_global(RES, h_ini, h_fin, tmax, vmax)
    st.session_state['sel_p'] = _gl['nombre'] if _gl else ORDEN[0]['nombre']
    if _gp and st.session_state.get('_dia_pref') is None:
        st.session_state['w_dia_plan'] = str(_gp['dia'])


# ====================================================================== piezas compartidas
def cabecera(titulo, sub):
    clase = 'pill warn' if es_demo or 'antiguo' in ETIQUETA_ORIGEN else 'pill'
    st.html(f"""<div class="page-head"><div class="ph-t"><h1>{titulo}</h1><div class="q">{sub}</div></div>
    <div class="meta">Actualizado: {fecha_corta(ref)}<span class="{clase}"><span class="dot"></span>{ETIQUETA_ORIGEN}</span></div></div>""")
    if aviso_fuente and not es_demo:
        st.info('No pudimos descargar el pronóstico de esta hora; te mostramos el último que descargamos (sigue cubriendo los próximos días).',
                icon=':material/history:', title='Usando el último pronóstico guardado')
    elif aviso_fuente:
        st.warning('No pudimos descargar el pronóstico de hoy, así que te mostramos datos de ejemplo (julio 2024). No los uses para decidir tu salida.',
                   icon=':material/wifi_off:', title='Sin conexión al pronóstico en vivo')


def pie():
    st.caption(f'{AVISO} Los límites de temperatura y viento son criterios del equipo, no normas oficiales. Tiempos de ruta según agencias de turismo de Huaraz.')


def tag(estado, texto=None):
    return f'<span class="tag {CLASE[estado]}"><i></i>{texto or NOM_CORTO[estado]}</span>'


def lista_fuentes(items):
    out = ''
    for txt, clave in items:
        nombre, url = C.FUENTES[clave]
        src = f'<a class="src" href="{url}" target="_blank" rel="noopener" title="{esc(nombre)}">fuente</a>' if url.startswith('http') else ''
        out += f'<li>{esc(txt)} {src}</li>'
    return out


def enlace_fuente(clave):
    nombre, url = C.FUENTES[clave]
    return (f'<a class="src" href="{url}" target="_blank" rel="noopener" title="Fuente: {esc(nombre)}">fuente</a>'
            if url.startswith('http') else '')


def tarjetas(items, cls=''):
    """items: dicts con titulo, por, icono y (opcional) fuente. Tarjetas con ícono que aparecen de a poco."""
    return f'<div class="mo-grid {cls}">' + ''.join(
        f'<div class="mo-it" style="--i:{n}"><div class="mo-ic">{IL.icono(it["icono"], 20)}</div><div class="mo-tx"><b>{esc(it["titulo"])}</b>'
        f'{"<i>" + esc(it["por"]) + "</i>" if it.get("por") else ""}'
        f'{enlace_fuente(it["fuente"]) if it.get("fuente") else ""}</div></div>' for n, it in enumerate(items)) + '</div>'


def partir(txt, icono, fuente=None):
    """Frase larga -> tarjeta con título corto y explicación (corta en «:» o en el primer punto)."""
    txt = txt.strip()
    if ':' in txt[:90]:
        t_, d_ = txt.split(':', 1)
    elif '. ' in txt:
        t_, d_ = txt.split('. ', 1); t_ += '.'
    else:
        t_, d_ = txt, ''
    d_ = d_.strip()
    return dict(titulo=t_.strip()[:1].upper() + t_.strip()[1:], por=d_[:1].upper() + d_[1:] if d_ else '', icono=icono, fuente=fuente)


def sos_html():
    """Teléfonos de emergencia (se pueden tocar para llamar desde el celular) y qué hacer si hay un accidente."""
    tarj = ''.join(
        f'<a class="sos-c{" principal" if c.get("principal") else ""}" href="tel:{c["marcar"]}" style="--i:{n}">'
        f'<em>{IL.icono(c["icono"], 20)}</em><div class="sos-tx"><small>{esc(c["nombre"])}</small><b>{esc(c["tel"])}</b><i>{esc(c["para"])}</i></div>'
        f'<span class="sos-ll">Llamar</span></a>' for n, c in enumerate(C.CONTACTOS))
    pasos = ''.join(f'<li>{esc(p_)}</li>' for p_ in C.SI_ACCIDENTE)
    return (f'<div class="sos"><div class="sos-h"><em>{IL.icono("escudo", 18)}</em><div>Emergencias en la Cordillera Blanca'
            '<span>Guarda estos números en tu celular antes de salir: arriba casi no hay señal. En el celular, tócalos para llamar.</span></div></div>'
            f'<div class="sos-grid">{tarj}</div><div class="sos-pasos"><b>Si hay un accidente</b><ol>{pasos}</ol></div>'
            f'<div class="sos-src">Números verificados en diciembre de 2026 ({enlace_fuente("contactos")}). 105, 106 y 116 son gratuitos desde cualquier celular.</div></div>')


def grupo(titulo, icono, cls, cuerpo, n=None):
    cuenta = f'<span>{n}</span>' if n else ''
    return f'<div class="mo-g {cls}"><div class="mo-h"><em>{IL.icono(icono, 16)}</em>{esc(titulo)}{cuenta}</div>{cuerpo}</div>'


def icono_punto(txt):
    t = txt.lower()
    for clave, ic in (('mirador', 'ojo'), ('vista', 'ojo'), ('kayak', 'gota'), ('laguna', 'gota'), ('nevado', 'monte'), ('huascar', 'monte'),
                      ('macizo', 'monte'), ('sendero', 'pie'), ('foto', 'camara')):
        if clave in t:
            return ic
    return 'brujula'


@st.fragment
def checklist_mochila(opciones):
    """Lista para marcar lo que ya está en la mochila (solo se vuelve a dibujar esta parte)."""
    clave = 'mochila_' + str(abs(hash(tuple(opciones))) % 10**8)
    marcadas = st.pills('¿Ya lo empacaste? Tócalo para marcarlo', opciones, selection_mode='multi', key=clave)
    n, tot = len(marcadas or []), len(opciones)
    st.progress(n / tot if tot else 0, text='¡Mochila lista! Buen viaje.' if tot and n == tot else f'Mochila: {n} de {tot} listos')


def dia_mask(r, dia):
    d = pd.Timestamp(dia).date()
    return np.array([x.date() == d for x in r['horas']])


def dia_txt(dia):
    d = pd.Timestamp(dia)
    rel = D.dia_relativo(d, ref)
    base = f"{D.DIAS[d.weekday()]} {d.day} {D.MESES[d.month - 1]}"
    return f"{rel} ({base})" if rel in ('hoy', 'mañana', 'pasado mañana') else base


def abrir_plan(nombre, dia=None):
    st.session_state['sel_p'] = nombre
    if dia is not None:
        st.session_state['w_dia_plan'] = str(dia)
    st.session_state['modulo'] = MODULOS[0]


def mejor_dia(r):
    pl = D.plan_salida(r, h_ini, h_fin, tmax, vmax)
    return next((x for x in pl if x['tipo'] == 'apta'), None) or next((x for x in pl if x['tipo'] == 'dudosa'), None)


def timeline(r, cursor=None):
    """Franja de estados por hora (72 h) con marcas de día."""
    h, cod = r['horas'], r['cod_m']; n = len(h)
    segs, i = '', 0
    while i < n:
        j = i
        while j + 1 < n and cod[j + 1] == cod[i]:
            j += 1
        fin_ = h[j] + pd.Timedelta(hours=1)
        tip = f"{D.dia_relativo(h[i], ref)} {D.fmt_hora(h[i])}–{D.fmt_hora(fin_)} · {D.NOMBRE_ESTADO[int(cod[i])]}"
        segs += f'<span title="{tip}" style="flex:{j - i + 1};background:{COL[int(cod[i])]}"></span>'
        i = j + 1
    marcas = ''.join(f'<span class="tk day" style="left:{100 * k / n:.2f}%">{D.dia_relativo(h[k], ref).capitalize() if k else "Ahora"}</span>'
                     for k in range(n) if k <= 0.86 * n and (k == 0 or h[k].hour == 0))
    cur = f'<span class="cur" style="left:{100 * (cursor + .5) / n:.2f}%"></span>' if cursor is not None else ''
    return f'<div class="tl2"><div class="segs">{segs}{cur}</div><div class="ticks">{marcas}</div></div>'


ESC_RELIEVE = [[0, '#C9DDE3'], [.3, '#E6ECE6'], [.6, '#F1EDE4'], [.85, '#FAF7F1'], [1, '#FFFFFF']]
ESC_DIV = [[0, '#2B7BA6'], [.25, '#9CCBE0'], [.5, '#F2EFE9'], [.75, '#E9B795'], [1, '#C4694A']]


def _escala(pares):
    pos = [min(max(p, 0.0), 1.0) for p, _ in pares]; pos[0] = 0.0; pos[-1] = 1.0
    for i in range(1, len(pos) - 1):
        pos[i] = min(max(pos[i], pos[i - 1] + 1e-3), 1.0 - 1e-3 * (len(pos) - 1 - i))
    return [[p, c] for p, (_, c) in zip(pos, pares)]


def esc_temp(lo, hi):
    f0 = (0 - lo) / (hi - lo)
    return _escala([(0, '#2B7BA6'), (f0 * .55, '#7DB9D6'), (f0 - .03, '#D6E9F0'), (f0, '#F2EFE9'), (f0 + .12, '#EBC3A8'), (1, '#C4694A')])


@st.cache_data(show_spinner=False)
def relieve_z():
    """Relieve suave: altitud normalizada + sombreado (luz del noroeste), con el DEM del modelo."""
    dem = np.asarray(M['dem'], float)
    gy, gx = np.gradient(dem, 3000.0, 3000.0 * np.cos(np.deg2rad(9.3)))
    pend = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, -gy)
    zen, az = np.deg2rad(45), np.deg2rad(315)
    sombra = np.clip(np.cos(zen) * np.cos(pend) + np.sin(zen) * np.sin(pend) * np.cos(az - asp), 0, 1)
    sombra = (sombra - sombra.min()) / (np.ptp(sombra) + 1e-9)
    alt = (dem - dem.min()) / (np.ptp(dem) + 1e-9)
    return .45 * alt + .55 * sombra, dem


def malla_gfs_T():
    """GFS 27 km llevado a la cuadrícula de 3 km (interpolación bilineal), en °C: (H,70,35)."""
    wlat, wlon = np.asarray(M['wlat']), np.asarray(M['wlon'])
    glat_, glon_ = np.asarray(M['glat']), np.asarray(M['glon'])
    fy = (wlat[:, None] - glat_[0]) / (glat_[1] - glat_[0]); fx = (wlon[None, :] - glon_[0]) / (glon_[1] - glon_[0])
    y0 = np.clip(np.floor(fy), 0, len(glat_) - 2).astype(int); x0 = np.clip(np.floor(fx), 0, len(glon_) - 2).astype(int)
    y0, x0 = np.broadcast_arrays(y0, x0)
    wy = np.broadcast_to(np.clip(fy - np.floor(fy).clip(0, len(glat_) - 2), 0, 1), y0.shape); wx = np.broadcast_to(np.clip(fx - np.floor(fx).clip(0, len(glon_) - 2), 0, 1), y0.shape)
    Xv = X[idx][..., 1] - 273.15
    return (1 - wy) * (1 - wx) * Xv[:, y0, x0] + (1 - wy) * wx * Xv[:, y0, x0 + 1] + wy * (1 - wx) * Xv[:, y0 + 1, x0] + wy * wx * Xv[:, y0 + 1, x0 + 1]


def mapa(capa, kk, sel, alto):
    """Mapa del explorador: relieve, capa opcional y lagunas coloreadas según el consejo a esa hora."""
    wlat, wlon = np.asarray(M['wlat']), np.asarray(M['wlon'])
    Zr, dem = relieve_z()
    tr = [go.Heatmap(z=Zr, x=wlon, y=wlat, colorscale=ESC_RELIEVE, zsmooth='best', showscale=False, text=dem, hovertemplate='%{text:.0f} m s. n. m.<extra></extra>')]
    cb = dict(thickness=9, len=.5, x=1.0, tickfont=dict(size=10), outlinewidth=0)
    if capa.startswith('Temp'):
        Z = P[kk][..., 1] - 273.15; lo_, hi_ = min(float(np.nanpercentile(Z, 1)), -2.0), max(float(np.nanpercentile(Z, 99)), 2.0)
        tr.append(go.Heatmap(z=Z, x=wlon, y=wlat, zmin=lo_, zmax=hi_, colorscale=esc_temp(lo_, hi_), zsmooth='best', opacity=.72, text=dem,
                             hovertemplate='%{z:.1f} °C · %{text:.0f} m<extra></extra>', colorbar=dict(title=dict(text='°C', font=dict(size=11)), **cb)))
    elif capa.startswith('Vien'):
        Z = np.hypot(P[kk][..., 2], P[kk][..., 3]) * 3.6
        tr.append(go.Heatmap(z=Z, x=wlon, y=wlat, zmin=0, zmax=float(max(30, np.nanpercentile(Z, 99))), colorscale=[[0, '#F2EFE9'], [.4, '#BFDDEA'], [.75, '#4C9BC0'], [1, '#14587A']],
                             zsmooth='best', opacity=.72, text=dem, hovertemplate='%{z:.0f} km/h · %{text:.0f} m<extra></extra>', colorbar=dict(title=dict(text='km/h', font=dict(size=11)), **cb)))
    tr.append(go.Contour(z=np.asarray(M['dem']), x=wlon, y=wlat, showscale=False, hoverinfo='skip', contours=dict(coloring='none', start=1000, end=6500, size=500),
                         line=dict(color='rgba(40,70,85,.28)', width=.7)))
    sel_i = [r['nombre'] for r in RES].index(sel)
    cods = [int(r['cod_m'][kk]) for r in RES]
    tr.append(go.Scatter(
        x=[r['lon'] for r in RES], y=[r['lat'] for r in RES], mode='markers+text', cliponaxis=False, showlegend=False,
        text=[f"<b>{r['nombre'].replace('Laguna ', '')}</b>" if i == sel_i else r['nombre'].replace('Laguna ', '') for i, r in enumerate(RES)],
        textposition='top center', textfont=dict(size=12, color='#14323F'),
        hovertext=[f"{r['nombre']} · {r['altitud']:.0f} m · {NOM_CORTO[c]}<br>Tócala para ver su plan" for r, c in zip(RES, cods)], hoverinfo='text',
        marker=dict(size=[26 if i == sel_i else 18 for i in range(len(RES))], color=[COL[c] for c in cods],
                    line=dict(color=['#14323F' if i == sel_i else '#FFFFFF' for i in range(len(RES))], width=[4 if i == sel_i else 2.5 for i in range(len(RES))])),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
    eje = dict(showgrid=False, zeroline=False, showline=False, showticklabels=False, constrain='domain')
    fig = go.Figure(tr)
    fig.update_layout(height=alto, margin=dict(l=2, r=2, t=2, b=2), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#E8F0F2', dragmode='pan', clickmode='event+select',
                      showlegend=False, uirevision='mapa', xaxis=dict(range=list(MAPA_LON), **eje), yaxis=dict(range=list(MAPA_LAT), scaleanchor='x', scaleratio=1, **eje))
    return fig


def punto_clic(estado):
    try:
        pts = estado['selection']['points']
    except Exception:
        return None
    for pt in pts or []:
        x, y = pt.get('x'), pt.get('y')
        if x is None or y is None:
            continue
        for r in RES:
            if abs(r['lon'] - float(x)) < 1e-4 and abs(r['lat'] - float(y)) < 1e-4:
                return r['nombre']
    return None


# ====================================================================== YAKU, el asistente (en todas las secciones)
def ctx_asistente():
    return dict(res=RES, por_nombre=POR_NOMBRE, lagunas=LAGUNAS, ref=ref, tmax=tmax, vmax=vmax, h_ini=h_ini, h_fin=h_fin, iso=ISO,
                sel=st.session_state['sel_p'], dia_sel=st.session_state.get('w_dia_plan'), pf=PF_, aj=AJ, nombre=NOMBRE,
                motivo_pf=MOTIVO_PF, dia_txt=dia_txt)


def _yaku_preguntar(q):
    q = (q or '').strip()
    if not q:
        return
    ss = st.session_state
    hist = ss.setdefault('yaku', [])
    clave = _clave_ia()
    ctx = ctx_asistente()
    previo = [(rol, x['texto']) for rol, x in hist]
    res_ = AS.responder_ia(q, ctx, previo, clave) if AS.ia_disponible(clave) else AS.responder(q, ctx)
    hist.append(('user', dict(texto=q)))
    hist.append(('bot', res_))


def _yaku_chip():
    ss = st.session_state
    k = f"yaku_pill_{ss.get('yaku_n', 0)}"
    _yaku_preguntar(ss.get(k))
    ss['yaku_n'] = ss.get('yaku_n', 0) + 1           # nuevas píldoras, sin selección


def _yaku_input():
    _yaku_preguntar(st.session_state.get('yaku_in'))


def _yaku_abrir(nombre, dia):
    abrir_plan(nombre, pd.Timestamp(dia).date())


@st.dialog(f'{AS.NOMBRE_ASISTENTE} · tu asistente de viaje', width='medium', position='right', icon=':material/water_drop:')
def dialogo_yaku():
    ss = st.session_state
    hist = ss.setdefault('yaku', [])
    ia = AS.ia_disponible(_clave_ia())
    st.html(f'''<div class="yk-head"><div class="yk-av">{IL.icono('gota', 26)}</div><div><b>Hola{', ' + esc(NOMBRE) if NOMBRE else ''}, soy {AS.NOMBRE_ASISTENTE}</b>
    <span>Conozco el pronóstico de las 4 lagunas, tu plan y lo que nos contaste. Respondo al instante.</span></div></div>''')
    for rol, x in hist[-12:]:
        with st.chat_message('user' if rol == 'user' else 'assistant', avatar=':material/person:' if rol == 'user' else ':material/water_drop:'):
            st.markdown(x['texto'])
    ultimo = hist[-1][1] if hist and hist[-1][0] == 'bot' else {}
    if ultimo.get('accion'):
        lag_, dia_ = ultimo['accion']
        if st.button(f'Abrir el plan: {lag_}, {dia_txt(dia_)}', icon=':material/arrow_forward:', type='primary', key='yaku_abrir',
                     on_click=_yaku_abrir, args=(lag_, dia_)):
            st.rerun()
    sug = ultimo.get('sugerencias') or AS.sugerencias_inicio(ctx_asistente())
    st.pills('Preguntas rápidas', sug, key=f"yaku_pill_{ss.get('yaku_n', 0)}", on_change=_yaku_chip, label_visibility='collapsed')
    st.chat_input('Escribe tu pregunta… ej.: ¿puedo ir a Parón mañana?', key='yaku_in', on_submit=_yaku_input)
    st.caption(('Respuestas redactadas por Claude (IA) con los datos de la app. ' if ia else 'Respuestas calculadas al instante con el pronóstico de 3 km. ')
               + 'Es una guía: no predice aluviones ni reemplaza a un médico o guía.')


def boton_yaku(clave, etiqueta=None, tipo='secondary'):
    if st.button(etiqueta or f'Pregúntale a {AS.NOMBRE_ASISTENTE}', icon=':material/forum:', key=clave, type=tipo):
        dialogo_yaku()


def bloques_pdf(r, p, consejo, porq, esc_rows, lleva, ideas, prec, plan):
    """Contenido del PDF «Mi visita» (sirve sin conexión en la ruta)."""
    b = [('h', 'Nuestro consejo'), ('p', consejo)] + [('li', porq)]
    if p and p['tipo']:
        b += [('h', 'Tu día, paso a paso'),
              ('li', [f"{p['salir']:02d}:00 · empiezas a caminar desde el inicio del sendero",
                      f"{p['llegar']:02d}:00 · llegas a la laguna ({r['subida_h']} h de subida)",
                      f"{p['llegar'] + D.PERMANENCIA_H:02d}:00 · empiezas a bajar",
                      f"{p['volver']:02d}:00 · estás de vuelta ({r['bajada_h']} h de bajada)"])]
    b += [('h', 'Cómo se verá y se sentirá allá arriba'), ('li', [f'{tit}: {fr}' for _, tit, fr in esc_rows])]
    b += [('h', 'Qué llevar'), ('li', lleva), ('h', 'Qué hacer y explorar'), ('li', ideas), ('h', 'Precauciones'), ('li', prec)]
    filas = [['Día', 'Consejo', 'Salida sugerida']]
    for x in plan:
        t_, _ = TR.titulo(x['tipo'], r['conf_baja'])
        filas.append([dia_txt(x['dia']).capitalize(), t_, f"salir {x['salir']:02d}:00 · volver {x['volver']:02d}:00" if x['tipo'] in ('apta', 'dudosa') else '—'])
    b += [('h', 'Los próximos días en esta laguna'), ('tabla', filas),
          ('p', f'Pronóstico descargado el {fecha_corta(ref)} (hora de Lima). Si puedes, vuelve a revisarlo la noche antes de salir.'),
          ('pie', AVISO + ' Límites de temperatura y viento: criterios del equipo, no oficiales. Tiempos de ruta: agencias de turismo.')]
    return b


def datos_guia(r, p, consejo, ccls, porq, escena, tramos, mo, aj, dinam, fijas, ideas, plan):
    """Todo lo que va en la guía PDF, en lenguaje para alguien que nunca ha ido."""
    cap = lambda t_: t_[:1].upper() + t_[1:]
    apto = p and p.get('tipo') in ('apta', 'dudosa')
    pasos = None
    if apto:
        pasos = [(f"{p['salir']:02d}:00", 'Sales', 'desde el inicio del sendero'),
                 (f"{p['llegar']:02d}:00", 'Llegas', f"a la laguna, tras {r['subida_h']:g} h de subida"),
                 (f"{p['llegar'] + D.PERMANENCIA_H:02d}:00", 'Empiezas a bajar', f'después de {D.PERMANENCIA_H} h en la laguna'),
                 (f"{p['volver']:02d}:00", 'De vuelta', f"al inicio, tras {r['bajada_h']:g} h de bajada")]
    antes = [('Revisa otra vez el pronóstico la noche anterior', f'Esta guía usa el pronóstico descargado el {fecha_corta(ref)}. Si tienes internet, abre la app de nuevo.'),
             ('Duerme al menos una noche en Huaraz antes de subir', 'Tu cuerpo necesita acostumbrarse a la altura (aclimatación).'),
             ('Cuéntale a alguien tu plan', 'A qué laguna vas y a qué hora vuelves' + (f" (hacia las {p['volver']:02d}:00)" if apto else '') + '.'),
             ('Coordina el transporte hasta el inicio del sendero', 'Con una agencia autorizada o un transporte de confianza desde Huaraz. Acuerda también la hora de regreso.'),
             ('Lleva tu documento de identidad y efectivo', 'Para la entrada al parque y el transporte. Consulta el precio vigente con SERNANP o tu agencia.'),
             ('Carga el celular y lleva una batería extra', 'Arriba casi no hay señal y el frío descarga las baterías.'),
             ('Guarda esta guía en tu celular o imprímela', 'Funciona sin internet.')]
    if apto:
        antes.insert(3, ('Desayuna y llega puntual al inicio del sendero', f"Empieza a caminar a las {p['salir']:02d}:00: las mejores horas son las primeras."))
    mochila = ([('Especial para ti', [(x, '') for x in aj['llevar']])] if aj['llevar'] else []) + \
              [(g_, [(it['titulo'], it['por']) for it in its if not it.get('consejo')]) for g_, _, its in mo]
    consejos_sol = [f"{it['titulo']}. {it['por']}" for _, _, its in mo for it in its if it.get('consejo')]
    oxi = (1 - np.exp(-r['altitud'] / 7990)) * 100
    return dict(
        laguna=r['nombre'], altitud=r['altitud'], cls=ccls, consejo=consejo, porque=porq, dia_txt=dia_txt(p['dia']),
        subtitulo=(f'Plan para {NOMBRE} - ' if NOMBRE else '') + f"{dia_txt(p['dia']).capitalize()} - {r['altitud']:.0f} m de altura - "
                  f"{r['subida_h']:g} h de subida y {r['bajada_h']:g} h de bajada",
        foto=IL.foto_archivo(r['nombre'])[0], credito=IL.foto_archivo(r['nombre'])[1] or '',
        alternativa=next(((dia_txt(x['dia']), f"{x['salir']:02d}:00", f"{x['volver']:02d}:00", TR.titulo(x['tipo'], r['conf_baja'])[0].lower().strip('¡!'))
                          for tipo_ in ('apta', 'dudosa') for x in plan if x['tipo'] == tipo_), None) if not apto else None,
        pasos=pasos, tramos=tramos, escena=[(t_, f_) for _, t_, f_ in escena], antes=antes, mochila=mochila,
        subida_h=r['subida_h'], bajada_h=r['bajada_h'], visita=[cap(x) for x in ideas] + consejos_sol,
        prec_dia=dinam, prec_ti=aj['prec'], prec_siempre=[t_ for t_, _ in fijas],
        clima=[('Niebla o nubes bajas', 'No salgas del sendero marcado. Si dejas de ver el camino, espera a que aclare o regresa por donde viniste.'),
               ('Lluvia, granizo o nieve', 'Ponte el impermeable y empieza a bajar con calma: las piedras y el barro se vuelven resbalosos.'),
               ('Viento fuerte', 'Aléjate de bordes y crestas, abrígate y baja si te cuesta mantener el equilibrio.'),
               ('Truenos o relámpagos', 'Baja de las zonas altas y abiertas. No te quedes junto al agua ni bajo rocas sueltas.'),
               ('Ruido fuerte, caída de hielo o rocas, olas en la laguna', 'Aléjate de la orilla y del pie del glaciar y sube a terreno alto, lejos del cauce del río.')],
        altura_leve=['Dolor de cabeza, cansancio, náuseas o mareo.', 'Qué hacer: para, descansa, toma agua y camina más lento.',
                     'Si en 1 hora no mejoras, empieza a bajar.'],
        altura_grave=['Confusión, no poder caminar derecho o mucho sueño.', 'Falta de aire estando quieto, tos que no para o dolor en el pecho.',
                      'Qué hacer: baja de inmediato, acompañado, y busca atención médica.'],
        proximos=[(dia_txt(x['dia']).capitalize(), *TR.titulo(x['tipo'], r['conf_baja']),
                   f"sal {x['salir']:02d}:00 - vuelve {x['volver']:02d}:00" if x['tipo'] in ('apta', 'dudosa') else 'no recomendado') for x in plan],
        glosario=[('m de altura (m s. n. m.)', f"Metros sobre el nivel del mar. A {r['altitud']:.0f} m hay cerca de {oxi:.0f} % menos oxígeno que en la costa: por eso te cansas más rápido."),
                  ('Aclimatación', 'Darle tiempo al cuerpo para acostumbrarse a la altura: dormir en Huaraz, comer ligero y subir despacio.'),
                  ('Sensación térmica', 'El frío que siente tu cuerpo. Con viento se siente más frío que lo que marca el termómetro.'),
                  ('Deshielo', 'Cuando el hielo de los glaciares se derrite con el calor del día: hay más agua y barro en el sendero.'),
                  ('Humedad', 'Cuánta agua hay en el aire. Cerca de 100 % significa niebla, lluvia o nieve.'),
                  ('Nivel de congelación', 'La altura donde la temperatura llega a 0 °C. Por encima, el agua se congela.'),
                  ('Viento en km/h', 'Menos de 10: suave. De 10 a 30: se nota. Más de 40: fuerte, cuesta caminar.'),
                  ('SERNANP', 'La institución del Perú que administra el Parque Nacional Huascarán.')],
        descargado=fecha_corta(ref), aviso=AVISO + ' Los límites de temperatura y viento son criterios del equipo, no normas oficiales. '
                                             'Los tiempos de ruta vienen de agencias de turismo de Huaraz.')


# ====================================================================== PASAPORTE: datos y diálogo para sellar una laguna
def mis_viajes(cod):
    viajes = list(st.session_state['viajes_sesion'])
    if cod:
        dfv, _ = db.leer('viajes', SECRETS)
        if dfv is not None and len(dfv) and 'codigo' in dfv:
            viajes = dfv[dfv['codigo'].astype(str).str.upper() == cod].to_dict('records') + [v for v in viajes if v.get('codigo') != cod]
    return viajes


def mis_recuerdos(cod):
    recs = list(st.session_state['recuerdos_sesion'])
    if cod:
        dfr, _ = db.leer('recuerdos', SECRETS)
        if dfr is not None and len(dfr) and 'codigo' in dfr:
            recs = dfr[dfr['codigo'].astype(str).str.upper() == cod].to_dict('records') + [x for x in recs if x.get('codigo') != cod]
    return recs


def pronostico_en(lag, fecha, viajes):
    """Temperatura y humedad pronosticadas a la hora de llegada de ese día (si aún está en el pronóstico)."""
    r_ = POR_NOMBRE.get(lag)
    if r_ is None:
        return None
    v = next((x for x in viajes if x.get('laguna') == lag and str(x.get('fecha_viaje'))[:10] == str(fecha)[:10] and isinstance(x.get('salir'), str)), None)
    hora = int(v['salir'][:2]) + int(r_['subida_h']) if v else 10
    mom = pd.Timestamp(str(fecha)[:10]) + pd.Timedelta(hours=hora)
    if not len(r_['horas']):
        return None
    k = int(np.argmin(np.abs((r_['horas'] - mom).total_seconds())))
    if abs((r_['horas'][k] - mom).total_seconds()) > 5400:
        return None
    return dict(T=float(r_['Tm'][k]), RH=float(r_['RHm'][k]))


@st.cache_data(show_spinner=False, max_entries=40)
def postal_png(lag, fecha, alt, estrellas, frase, nombre, foto):
    return DI.postal(lag, fecha, alt, estrellas, frase, nombre, foto)


def registrar_obs(lag, mom, t_obs, v_obs=np.nan):
    """Guarda la temperatura medida junto a lo que pronosticamos a esa hora (para «¿Acertamos?»)."""
    r_ = POR_NOMBRE[lag]
    k = int(np.argmin(np.abs((r_['horas'] - mom).total_seconds()))) if len(r_['horas']) else None
    dentro = k is not None and abs((r_['horas'][k] - mom).total_seconds()) <= 1800
    fila = dict(laguna=lag, fecha_hora_lima=mom.strftime('%Y-%m-%d %H:%M'), t_obs=t_obs, v_obs=v_obs,
                t_mod=round(float(r_['Tm'][k]), 2) if dentro else np.nan, v_mod=round(float(r_['Vm'][k]), 2) if dentro else np.nan,
                t_gfs=round(float(r_['Tg'][k]), 2) if dentro else np.nan, v_gfs=round(float(r_['Vg'][k]), 2) if dentro else np.nan)
    db.insertar('diario_visitas', fila, SECRETS)


@st.dialog('Sella tu pasaporte', icon=':material/approval:', width='medium')
def dialogo_recuerdo(lag=None, fecha=None):
    n = st.session_state.get('rc_n', 0)          # sufijo: cada recuerdo nuevo empieza con el formulario limpio
    if lag is None:
        a, b = st.columns(2)
        lag = a.selectbox('¿Qué laguna visitaste?', NOMBRES_LAG, key=f'rc_lag{n}')
        fecha = b.date_input('¿Cuándo fuiste?', value=ref.date(), max_value=ref.date(), key=f'rc_fecha{n}')
    else:
        st.html(f'<div class="dk">{esc(DI.fecha_corta(fecha))}</div><div class="dt" style="margin-bottom:0">{esc(lag)}</div>')
    st.caption('Toca las respuestas: toma menos de un minuto. No te pedimos nada de tu salud.')
    est_ = st.feedback('stars', key=f'rc_est{n}')
    cielo = st.pills('¿Cómo estaba el cielo?', DI.CIELO, key=f'rc_cielo{n}')
    nev = st.pills('¿Viste los nevados?', DI.NEVADOS, key=f'rc_nev{n}')
    frio = st.pills('¿Qué tal el frío?', DI.FRIO, key=f'rc_frio{n}')
    esf = st.pills('¿Qué tan exigente fue la caminata?', DI.ESFUERZO, key=f'rc_esf{n}')
    txt = st.text_area('Lo que más te gustó (opcional)', max_chars=140, key=f'rc_txt{n}', placeholder='Ej.: el color del agua y ver el Artesonraju despejado')
    foto = st.file_uploader('Una foto para tu postal (opcional)', type=['jpg', 'jpeg', 'png'], key=f'rc_foto{n}',
                            help='No guardamos tu foto: solo la usamos para armar tu postal mientras tengas la página abierta.')
    with st.expander('¿Mediste la temperatura allá arriba? (opcional)', icon=':material/thermostat:'):
        usar_t = st.toggle('Sí, la medí', key=f'rc_ut{n}')
        t_obs = st.number_input('Temperatura en la laguna (°C)', -20.0, 25.0, 3.0, 0.5, key=f'rc_t{n}', disabled=not usar_t)
        h_obs = st.time_input('¿A qué hora?', value=pd.Timestamp('2000-01-01 10:00').time(), key=f'rc_h{n}', disabled=not usar_t)
    if st.button('Sellar mi pasaporte', type='primary', icon=':material/approval:', width='stretch', key=f'rc_ok{n}'):
        cod = (st.session_state.get('w_codigo') or '').strip().upper()
        fila = dict(codigo=cod, laguna=lag, fecha_viaje=str(fecha)[:10], estrellas=(est_ + 1) if est_ is not None else None,
                    cielo=cielo, nevados=nev, frio=frio, esfuerzo=esf, recuerdo=(txt or '').strip() or None, t_obs=float(t_obs) if usar_t else None)
        if cod:
            db.insertar('recuerdos', fila, SECRETS)
        else:
            st.session_state['recuerdos_sesion'].append(fila)
        if foto is not None:
            st.session_state['postales'][DI.clave(lag, fecha)] = foto.getvalue()
        if usar_t:
            registrar_obs(lag, pd.Timestamp.combine(pd.Timestamp(str(fecha)[:10]).date(), h_obs), float(t_obs))
        st.session_state['rc_n'] = n + 1
        st.session_state['_toast'] = f'¡{lag} sellada en tu pasaporte! Descarga tu postal en «Mis recuerdos».'
        st.rerun()


def guardar_viaje(r, p, consejo, nota):
    fila = dict(codigo=(st.session_state.get('w_codigo') or '').strip().upper(), laguna=r['nombre'], fecha_viaje=str(p['dia'])[:10], decision=consejo,
                salir=f"{p['salir']:02d}:00" if p['tipo'] else None, nota=nota)
    if fila['codigo']:
        donde = db.insertar('viajes', fila, SECRETS)
        st.session_state['_msg_viaje'] = 'Guardado en tu diario' + (' (en la nube).' if donde == 'supabase' else ' (en este equipo).')
    else:
        st.session_state['viajes_sesion'].append(fila)
        st.session_state['_msg_viaje'] = 'Guardado en tu diario mientras tengas la página abierta. Crea tu código en «Mi perfil» para no perderlo.'


# ====================================================================== PERFIL (arriba a la derecha)
def _cb_codigo_nuevo():
    st.session_state['w_codigo'] = PF.nuevo_codigo()
    _recordar(st.session_state['w_codigo'])


def _cb_salir():
    for k in [k for k in st.session_state if k.startswith(('w_pf_', 'f_')) or k in ('w_codigo', 'registro_ok', 'sel_p', '_pf_msg')]:
        del st.session_state[k]
    st.query_params.clear()


def _cb_cargar_perfil():
    if _cargar_perfil(st.session_state.get('w_codigo')):
        _recordar(st.session_state['w_codigo'])
        st.session_state['_pf_msg'] = '¡Bienvenido de nuevo! Cargamos tu perfil. Los cuidados de salud no se guardan: márcalos otra vez si quieres.'
    else:
        st.session_state['_pf_msg'] = 'No encontramos ese código. Revisa que esté bien escrito o crea uno nuevo.'


def _cb_guardar_perfil():
    cod = (st.session_state.get('w_codigo') or '').strip().upper()
    if not cod:
        st.session_state['_pf_msg'] = 'Primero crea o escribe tu código de viajero.'; return
    ss = st.session_state
    donde = db.insertar('viajeros', dict(codigo=cod, edad_rango=ss.get('w_pf_edad'), experiencia=ss.get('w_pf_exp'), actividad=ss.get('w_pf_act'),
                                         nombre=(ss.get('w_pf_nombre') or None), acompanantes=ss.get('w_pf_acomp')), SECRETS, opcionales=('nombre', 'acompanantes'))
    ss['_pf_msg'] = 'Perfil guardado' + (' en la nube.' if donde == 'supabase' else ' en este equipo.')
    _recordar(cod)


cm1, cm2 = st.columns([5, 1.2], vertical_alignment='center')
with cm1:
    st.html(MARCA_RAHU)
with cm2:
    with st.popover('¿Qué es RAHU?', icon=':material/info:', width='stretch'):
        st.markdown(QUE_ES_RAHU)
cn1, cn2 = st.columns([5, 1.2], vertical_alignment='center')
with cn1:
    modulo = st.segmented_control('Sección', MODULOS, key='modulo', required=True, format_func=lambda m: f'{ICONOS[m]} {m}', label_visibility='collapsed', width='stretch')
with cn2:
    with st.popover(f'{NOMBRE}' if NOMBRE else 'Mi perfil', icon=':material/person:', width='stretch'):
        st.markdown('**Tu perfil**')
        st.caption('Con estos datos ajustamos los consejos y el límite de viento para ti.')
        st.text_input('¿Cómo te llamas?', key='w_pf_nombre', max_chars=40)
        st.selectbox('Edad', PF.EDADES, key='w_pf_edad')
        st.selectbox('Experiencia en altura', PF.EXPER, key='w_pf_exp')
        st.selectbox('¿Con quién vas?', PF.ACOMP, key='w_pf_acomp')
        st.selectbox('Actividad', PF.ACTIV, key='w_pf_act')
        st.multiselect('Cuidados de salud', PF.CONDS, key='w_pf_conds', placeholder='Ninguno', help='No se guardan. Esta guía no es consejo médico.')
        st.markdown('**Tu código de viajero**')
        st.text_input('Código de viajero', key='w_codigo', placeholder='Ej.: ABEJA-7K2QX', label_visibility='collapsed')
        with st.container(horizontal=True):
            st.button('Crear', on_click=_cb_codigo_nuevo, icon=':material/add:')
            st.button('Cargar', on_click=_cb_cargar_perfil, icon=':material/download:')
            st.button('Guardar', on_click=_cb_guardar_perfil, icon=':material/save:')
        if st.session_state.get('_pf_msg'):
            st.info(st.session_state['_pf_msg'])
        st.caption('Anota tu código: es la forma de recuperar tu diario. Quien lo tenga puede verlo. '
                   'Si guardas esta página en favoritos, la app te reconocerá al volver.')
        st.button('Salir y empezar de cero', on_click=_cb_salir, icon=':material/logout:', type='tertiary', key='b_salir')


# ====================================================================== MI PLAN
def _cb_laguna_plan():
    st.session_state['sel_p'] = st.session_state['w_sel_plan']


if modulo == MODULOS[0]:
    # clic en un marcador del mapa -> laguna elegida
    _sel0 = st.session_state['sel_p']
    _clic = punto_clic(st.session_state.get(f'mapa_{_sel0}'))
    if _clic and _clic != _sel0:
        st.session_state['sel_p'] = _clic

    cabecera(f'Hola, {esc(NOMBRE)}' if NOMBRE else 'Tu plan', 'Elige laguna y día: te decimos si conviene ir, por qué y cómo prepararte.')
    nombres = [r_['nombre'] for r_ in ORDEN]
    if st.session_state.get('w_sel_plan') != st.session_state['sel_p']:
        st.session_state['w_sel_plan'] = st.session_state['sel_p']
    with st.container(horizontal=True, vertical_alignment='bottom', key='selrow'):
        n_sel = st.selectbox('Laguna', nombres, key='w_sel_plan', on_change=_cb_laguna_plan,
                             format_func=lambda n: f"{n} · {POR_NOMBRE[n]['altitud']:.0f} m")
        r = POR_NOMBRE[n_sel]
        plan = D.plan_salida(r, h_ini, h_fin, tmax, vmax)
        if not plan:
            st.warning('No hay días completos dentro del pronóstico disponible.'); st.stop()
        por_dia = {str(x['dia']): x for x in plan}
        pref = st.session_state.pop('_dia_pref', None)
        if pref is not None:
            objetivo = str((ref.normalize() + pd.Timedelta(days=pref)).date())
            if objetivo in por_dia:
                st.session_state['w_dia_plan'] = objetivo
        if st.session_state.pop('_dia_mejor', False):
            _md = mejor_dia(r)
            if _md:
                st.session_state['w_dia_plan'] = str(_md['dia'])
        if st.session_state.get('w_dia_plan') not in por_dia:
            st.session_state['w_dia_plan'] = list(por_dia)[0]
        d_sel = st.selectbox('Día', list(por_dia), key='w_dia_plan',
                             format_func=lambda d_: f"{dia_txt(d_).capitalize()} · {TR.titulo(por_dia[d_]['tipo'], r['conf_baja'])[0]}")
    st.session_state['sel_p'] = n_sel
    p = por_dia[d_sel]
    m = dia_mask(r, p['dia']) & np.asarray(r['campo'])
    if not m.any():
        m = dia_mask(r, p['dia'])
    Td, Vd, RHd = r['Tm'][m], r['Vm'][m], r['RHm'][m]
    consejo, ccls = TR.titulo(p['tipo'], r['conf_baja'])
    k0 = int(np.argmin(np.abs((r['horas'] - (pd.Timestamp(p['dia']) + pd.Timedelta(hours=p['llegar'] if p['tipo'] else 12))).total_seconds())))
    iso_k = float(ISO[k0]) if np.isfinite(ISO[k0]) else None
    porq = TR.porque(r, p, Td, Vd, tmax, vmax, h_ini, h_fin, MOTIVO_PF)
    escena = TR.escena(r, p, float(r['Tm'][k0]), float(r['Vm'][k0]), float(r['RHm'][k0]), iso_k)

    # --- el consejo con la laguna ilustrada tal como estará, y su porqué
    T0, V0, RH0 = float(r['Tm'][k0]), float(r['Vm'][k0]), float(r['RHm'][k0])
    hora0 = p['llegar'] if p['tipo'] else 12
    arte = IL.escena_svg(r['nombre'], ccls, T0, V0, RH0, hora0, uid='hero',
                         titulo=f"Así se vería {r['nombre']} a las {hora0:02d}:00: {TR.frase_cielo(RH0).split(':')[0].lower()}")
    chips = [('termo', f'{T0:.0f} °C · se siente {TR.sensacion(T0, V0):.0f} °C', 'tmp'), ('viento', f'{V0 * 3.6:.0f} km/h', 'win'),
             ('monte', f"{r['altitud']:.0f} m", 'alt')]
    if p['tipo'] in ('apta', 'dudosa'):
        chips.insert(0, ('reloj', f"Sal a las {p['salir']:02d}:00", 'hor'))
    _tramos = TR.bloques_dia(r, p['dia'], h_ini, h_fin)
    st.html(f'''<div class="hero {ccls}">{arte}<div class="hero-sh"></div><div class="hero-in">
    <div class="hero-k">Nuestro consejo para ti · {esc(r['nombre'])} · {dia_txt(p['dia'])}</div>
    <div class="hero-t">{consejo}</div>
    <div class="chips">{''.join(f'<span class="chip {c}">{IL.icono(ic, 15)}{esc(t_)}</span>' for ic, t_, c in chips)}</div></div></div>
    <div class="why {ccls}"><div class="why-q">¿Por qué?</div><ul>{''.join(f'<li>{esc(x)}</li>' for x in porq)}</ul>
    {('<div class="why-q" style="margin-top:12px">Cómo cambia el día en la laguna</div><div class="dia3">' + ''.join(
        f'<div class="{c_}"><b>{esc(n_)} <span>{esc(h_)}</span></b><i>{esc(f_)}</i></div>' for n_, h_, c_, f_ in _tramos) + '</div>') if _tramos else ''}</div>''')
    if ccls != 'ok':
        alt = mejor_dia(r)
        alt_l = r
        if not alt or alt['dia'] == p['dia']:
            alt_l, alt = D.mejor_global(RES, h_ini, h_fin, tmax, vmax)
            if not alt or alt['tipo'] not in ('apta', 'dudosa') or (alt_l['nombre'] == r['nombre'] and alt['dia'] == p['dia']):
                alt = None
        if alt:
            with st.container(horizontal=True, vertical_alignment='center', key='altrow'):
                st.markdown(f":material/lightbulb: **Te proponemos:** {alt_l['nombre']}, {dia_txt(alt['dia'])}, saliendo a las {alt['salir']:02d}:00"
                            + (' (con cuidado).' if alt['tipo'] == 'dudosa' else '.'))
                st.button('Ver ese plan', icon=':material/arrow_forward:', key='b_alt', on_click=abrir_plan, args=(alt_l['nombre'], alt['dia']))
        else:
            st.caption('En los próximos días ninguna laguna tiene una salida segura. Vuelve a revisar mañana: el pronóstico se actualiza cada hora.')

    # --- tu día + cómo se sentirá | mapa
    izq, der = st.columns([1.1, 1], gap='medium')
    with izq:
        with st.container(key='card_dia'):
            if p['tipo']:
                cl = {'apta': 'ok', 'dudosa': 'dd', 'riesgo': 'rk'}[p['tipo']]
                st.html(f'''<h3>Tu día, paso a paso</h3><div class="steps {cl}">
                <div class="s1"><span>{IL.icono('sol', 14)} Sales</span><b>{p['salir']:02d}:00</b><i>desde el inicio del sendero</i></div><div class="arr">›</div>
                <div class="s2"><span>{IL.icono('gota', 14)} Llegas</span><b>{p['llegar']:02d}:00</b><i>tras {r['subida_h']} h de subida</i></div><div class="arr">›</div>
                <div class="s3"><span>{IL.icono('monte', 14)} Vuelves</span><b>{p['volver']:02d}:00</b><i>{D.PERMANENCIA_H} h allá + {r['bajada_h']} h de bajada</i></div></div>''')
            else:
                st.html('<h3>Tu día, paso a paso</h3><div class="note">Ese día no encontramos un horario para subir, quedarte y bajar con luz y buen clima.</div>')
            hora_txt = f"a las {p['llegar']:02d}:00, cuando llegues" if p['tipo'] else 'al mediodía'
            _sens = TR.sensacion(T0, V0)
            _tcls = 'frio' if _sens < 0 else 'fresco' if _sens < 8 else 'calido'
            _cls = {'Viento': ('viento', 'viento'), 'Cielo': ('nube', 'cielo'), 'Hielo y nieve': ('copo', 'hielo')}
            st.html(f'<h3 style="margin-top:18px">Cómo se verá y se sentirá allá arriba</h3><div class="note" style="margin:-8px 0 8px">{hora_txt.capitalize()}</div>'
                    + '<div class="tiles">' + ''.join(
                        f'<div class="tile {_cls.get(tit, ("termo", _tcls))[1]}"><div class="ti">{IL.icono(_cls.get(tit, ("termo", _tcls))[0], 20)}</div>'
                        f'<div><b>{esc(tit)}</b><span>{esc(fr)}</span></div></div>' for _, tit, fr in escena) + '</div>')
    with der:
        with st.container(key='card_mapa'):
            capa = st.segmented_control('Mostrar en el mapa', ['Relieve', 'Temperatura', 'Viento'], default='Relieve', key='capa', required=True)
            st.plotly_chart(mapa(capa, k0, n_sel, 360 if es_movil() else 430), key=f'mapa_{n_sel}', on_select='rerun', selection_mode='points',
                            alt=f"Mapa de las lagunas a la hora de llegada: {'; '.join(f'{x["nombre"]}, {NOM_CORTO[int(x["cod_m"][k0])].lower()}' for x in RES)}.",
                            config={'scrollZoom': True, 'displaylogo': False, 'modeBarButtonsToRemove': ['select2d', 'lasso2d', 'autoScale2d']})
            st.html('<div class="leyenda"><span class="ok">● Bien</span><span class="dd">● Con cuidado</span><span class="rk">● Mejor no</span>'
                    '<span class="n">a la hora de llegada · toca una laguna para ver su plan</span></div>')

    # --- qué llevar, qué hacer, precauciones
    t_lo, t_hi, v_hi, h_hi = float(np.nanmin(Td)), float(np.nanmax(Td)), float(np.nanmax(Vd)), float(np.nanmax(RHd))
    mo = C.mochila(t_lo, v_hi, h_hi, vmax, t_hi, r['subida_h'])
    imp = [(g, [(it['titulo'], it['fuente']) for it in items]) for g, _, items in mo]
    fijas, dinam = C.precauciones(r, p, tmax, vmax, plan, '')
    fila_l = next((l for l in LAGUNAS if l['nombre'] == r['nombre']), {})
    ideas = TR.que_hacer(fila_l.get('puntos'), PF_['act'], p['llegar'] if p['tipo'] else 9, D.PERMANENCIA_H) + AJ['expl']
    lleva = AJ['llevar'] + [t_ for _, it in imp for t_, _ in it]
    prec = dinam + AJ['prec'] + [t_ for t_, _ in fijas]
    st.html('<div class="sec">Prepárate</div>')
    t1, t2, t3 = st.tabs([':material/backpack: Qué llevar', ':material/explore: Qué hacer y explorar', ':material/health_and_safety: Precauciones'])
    with t1:
        chips_ = [('termo', f'{t_lo:.0f} a {t_hi:.0f} °C en la laguna'), ('viento', f'viento hasta {v_hi * 3.6:.0f} km/h'),
                  ('gota', f'humedad hasta {h_hi:.0f} %'), ('reloj', f'{r["subida_h"]:g} h de subida')]
        html_ = ('<div class="mo-intro"><div class="mo-big">' + IL.icono('mochila', 30) + '</div><div><b>Tu mochila para '
                 + esc(r['nombre']) + '</b><span>Armada con el pronóstico de ese día' + (' y con lo que nos contaste de ti' if PF_ACTIVO else '')
                 + '. Toca «fuente» para ver de dónde sale cada consejo.</span><div class="mo-cond">'
                 + ''.join(f'<em>{IL.icono(ic, 14, "#0B2545")}{esc(t_)}</em>' for ic, t_ in chips_) + '</div></div></div>')
        if AJ['llevar']:
            html_ += grupo('Especial para ti', 'estrella', 'g-ti', tarjetas([partir(x, 'estrella') for x in AJ['llevar']]), len(AJ['llevar']))
        for g_, ic_, items_ in mo:
            html_ += grupo(g_, ic_, 'g-' + g_.lower(), tarjetas(items_), len(items_))
        st.html(html_)
        checklist_mochila([x if len(x) < 34 else x[:32].rstrip() + '…' for x in AJ['llevar']] + [it['titulo'] for _, _, its in mo for it in its if not it.get('consejo')])
    with t2:
        puntos_ = [x.strip() for x in str(fila_l.get('puntos') or '').split(';') if x.strip()]
        sin_info = not puntos_ or puntos_[0].lower().startswith('sin información')
        extra_ = [x for x in ideas[(0 if sin_info else len(puntos_)) + 1:]]   # tras los puntos va la línea del tiempo en la laguna
        hito = lambda ic, h, t_, d_, cls='': (f'<div class="tl-it {cls}"><div class="tl-dot">{IL.icono(ic, 16)}</div><div class="tl-tx">'
                                             f'{f"<span>{h}</span>" if h else ""}<b>{esc(t_)}</b><i>{esc(d_)}</i></div></div>')
        con_hora = bool(p.get('tipo'))
        tl = hito('bota', f'{p["salir"]:02d}:00' if con_hora else '', 'Empiezas a caminar', f'Unas {r["subida_h"]:g} h de subida. Ve a tu ritmo y toma agua seguido.', 's1')
        if sin_info:
            tl += hito('alerta', '', 'Ruta poco conocida', 'No encontramos información turística: es una salida más técnica, mejor con guía.', 's4')
        else:
            tl += ''.join(hito(icono_punto(x), '', x[:1].upper() + x[1:].rstrip('.'), 'En el camino o en la laguna', 's2') for x in puntos_)
        tl += hito('gota', f'{p["llegar"]:02d}:00' if con_hora else '', 'Llegas a la laguna',
                   f'Tendrás alrededor de {D.PERMANENCIA_H} h para descansar, comer algo y tomar fotos.', 's2')
        tl += hito('bandera', f'{p["volver"]:02d}:00' if con_hora else '', 'De vuelta al inicio', f'Unas {r["bajada_h"]:g} h de bajada: cuida las rodillas.', 's3')
        _src, _cred = foto_laguna(r['nombre'])
        col_a, col_b = st.columns([1.15, 1]) if _src else (st.container(), None)
        with col_a:
            st.html('<div class="eyebrow gr">Tu visita, paso a paso</div><div class="tl">' + tl + '</div>'
                    + f'<div class="note" style="margin-top:6px">Tiempos de ruta según agencias de Huaraz; varían con el grupo.</div>')
        if col_b is not None:
            with col_b:
                st.html(f'<figure class="foto"><img src="{_src}" alt="Fotografía de {esc(r["nombre"])}"><figcaption>{_cred}</figcaption></figure>')
        if extra_:
            st.html(grupo('Ideas para ti', 'estrella', 'g-ti', tarjetas([partir(x, 'camara' if 'foto' in x.lower() else 'estrella') for x in extra_])))
    with t3:
        ic_fija = lambda t_: 'nobano' if 'bañes' in t_ else 'corazon' if 'Aclimát' in t_ else 'bandera' if 'guía' in t_ else 'reloj' if 'temprano' in t_ else 'escudo'
        html_ = ''
        if dinam:
            html_ += grupo('Para este día', 'alerta', 'g-dia', tarjetas([partir(x, 'alerta') for x in dinam]), len(dinam))
        else:
            html_ += grupo('Para este día', 'check', 'g-okd', tarjetas([dict(titulo='Nada fuera de lo común', por='Sigue tu plan y los cuidados de siempre.', icono='check')]))
        if AJ['prec']:
            html_ += grupo('Para ti', 'corazon', 'g-ti', tarjetas([partir(x, 'corazon') for x in AJ['prec']]), len(AJ['prec']))
        html_ += grupo('Siempre en el parque', 'escudo', 'g-siempre', tarjetas([partir(t_, ic_fija(t_), k_) for t_, k_ in fijas]), len(fijas))
        html_ += grupo('Si te sientes mal o te falta algo', 'corazon', 'g-casero', tarjetas(C.REMEDIOS)
                       + f'<div class="sos-grave">{IL.icono("alerta", 18)}<span><b>Señales graves.</b> {esc(C.SENALES_GRAVES)}</span></div>'
                       + f'<div class="sos-nota">{esc(C.AVISO_REMEDIOS)}</div>', len(C.REMEDIOS))
        html_ += sos_html()
        st.html(html_)

    # --- acciones: diario, PDF, compartir, preguntar, avisos
    msg = D.mensaje_clientes(r, p, ref, consejo, [t_ for _, it in imp for t_, _ in it], fijas)
    if NOMBRE:
        msg = f'Hola, soy {NOMBRE}. ' + msg
    nota = ' | '.join([D.texto_plan(p, ref), f"{r['Tm'][k0]:.0f} °C y viento de {r['Vm'][k0] * 3.6:.0f} km/h al llegar", 'Llevar: ' + '; '.join(lleva[:5])])
    try:
        pdf = pdf_plan.generar_guia(datos_guia(r, p, consejo, ccls, porq, escena, _tramos, mo, AJ, dinam, fijas, ideas, plan))
    except Exception:          # si algo falla en la guía a color, queda la versión sencilla
        pdf = pdf_plan.generar_pdf(f"Mi visita a {r['nombre']}", (f'Plan para {NOMBRE} · ' if NOMBRE else '') + f"{dia_txt(p['dia']).capitalize()} · {r['altitud']:.0f} m s. n. m.",
                                   bloques_pdf(r, p, consejo, porq, escena, lleva, ideas, prec, plan))
    st.html('<div class="sec">Llévalo contigo</div>')
    with st.container(horizontal=True, key='acciones'):
        st.button('Guardar en mi diario', type='primary', icon=':material/bookmark_add:', key='b_viaje', on_click=guardar_viaje, args=(r, p, consejo, nota))
        if pdf:
            st.download_button('PDF para llevar sin conexión', pdf, file_name=f"mi_visita_{r['nombre'].replace(' ', '_').lower()}.pdf", mime='application/pdf',
                               icon=':material/download:', key='b_pdf')
        else:
            st.download_button('Plan en texto (sin conexión)', msg, file_name='mi_visita.txt', icon=':material/download:', key='b_pdf')
        with st.popover('Compartir', icon=':material/share:'):
            st.caption('Envía tu plan a quien te acompaña o a tu familia.')
            st.link_button('Enviar por WhatsApp', 'https://wa.me/?text=' + urllib.parse.quote(msg), icon=':material/send:', width='stretch')
            st.code(msg, language=None, wrap_lines=True)
        boton_yaku('b_yaku_plan')
        with st.popover('Avisos', icon=':material/notifications:'):
            st.markdown(f'**Avisos de {r["nombre"]}**')
            st.caption('Deja un correo o WhatsApp y te avisaremos si cambia el pronóstico de esta laguna. Solo usamos el dato para eso.')
            cont = st.text_input('Correo o teléfono', key='w_contacto', placeholder='nombre@correo.com o +51 9XX XXX XXX')
            ok_c = st.checkbox('Acepto que guarden este dato para enviarme avisos', key='w_consent')
            if st.button('Quiero recibir avisos', disabled=not ok_c, key='b_avisos'):
                try:
                    donde = contacto.guardar(cont, r['nombre'], SECRETS)
                    st.success('¡Listo! Te avisaremos.' + ('' if donde == 'supabase' else ' (Guardado en este equipo.)'))
                except Exception as e:
                    st.error(str(e)[:160])
    if st.session_state.get('_msg_viaje'):
        st.toast(st.session_state.pop('_msg_viaje'), icon=':material/bookmark_added:')

    # --- datos para curiosos
    with st.expander('Ver los datos del pronóstico y ajustar límites', icon=':material/insights:'):
        st.html(f'<div class="note">Consejo hora a hora en {esc(r["nombre"])} (próximas {len(horas_lima)} h). La línea oscura es tu hora de llegada.</div>{timeline(r, k0)}')
        dm = dia_mask(r, p['dia']); hh = r['horas'][dm]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hh, y=r['Tm'][dm], name='Temperatura en la laguna', mode='lines', line=dict(color=AZUL, width=4, shape='spline'),
                                 fill='tozeroy', fillcolor='rgba(125,185,214,.18)'))
        fig.add_hline(y=tmax, line=dict(color='#C4694A', width=1.5, dash='dot'), annotation_text=f'deshielo desde {tmax:.1f} °C', annotation_position='top left')
        d0 = pd.Timestamp(p['dia'])
        if p['tipo']:
            fig.add_vrect(x0=d0 + pd.Timedelta(hours=p['salir']), x1=d0 + pd.Timedelta(hours=p['volver']), fillcolor='rgba(46,158,107,.10)', line_width=0,
                          annotation_text='tu caminata', annotation_position='top right', annotation_font=dict(size=10, color='#1F7A52'))
        fig.update_layout(height=280, margin=dict(l=6, r=6, t=8, b=6), plot_bgcolor='#fff', paper_bgcolor='rgba(0,0,0,0)', hovermode='x unified', showlegend=False,
                          yaxis=dict(title='°C', gridcolor='#EEF2F5'), xaxis=dict(gridcolor='#EEF2F5', tickformat='%H h'))
        st.plotly_chart(fig, config={'displayModeBar': False},
                        alt=f"Temperatura en {r['nombre']} ese día: de {np.nanmin(r['Tm'][dm]):.0f} a {np.nanmax(r['Tm'][dm]):.0f} °C; el deshielo empieza a {tmax:.1f} °C.")
        if np.isfinite(ISO[dm]).any():
            st.caption(f'Nivel de congelación ese día: entre {np.nanmin(ISO[dm]):.0f} y {np.nanmax(ISO[dm]):.0f} m (la laguna está a {r["altitud"]:.0f} m).')
        st.markdown('**Ajusta los límites** (valores de ejemplo del equipo; cámbialos según tu experiencia)')
        u1, u2 = st.columns(2)
        u1.slider('Deshielo: desde qué temperatura en la laguna pedir cuidado (°C)', -2.0, 8.0, st.session_state['tdesh'], 0.5, key='w_tdesh',
                  help=f'Sobre este valor el hielo se derrite (con cuidado). {D.DESHIELO_FUERTE:.0f} °C más arriba el deshielo es fuerte (mejor otro día).')
        u2.slider('Viento máximo (m/s)', 3.0, 20.0, st.session_state['vmax'], 1.0, key='w_vmax')
        st.slider('Horario en que quieres caminar', 4, 20, st.session_state['hor'], 1, key='w_hor', format='%d h')
    pie()


# ====================================================================== ¿QUÉ DÍA VOY?
elif modulo == MODULOS[1]:
    cabecera('¿Qué día me conviene?', 'Toca una casilla para abrir el plan de esa laguna en ese día.')
    _gl, _gp = D.mejor_global(RES, h_ini, h_fin, tmax, vmax)
    if _gp and _gp['tipo'] in ('apta', 'dudosa'):
        tt, cc = TR.titulo(_gp['tipo'], _gl['conf_baja'])
        _kk = int(np.argmin(np.abs((_gl['horas'] - (pd.Timestamp(_gp['dia']) + pd.Timedelta(hours=_gp['llegar']))).total_seconds())))
        _arte = IL.escena_svg(_gl['nombre'], cc, float(_gl['Tm'][_kk]), float(_gl['Vm'][_kk]), float(_gl['RHm'][_kk]), _gp['llegar'], uid='best')
        st.html(f'''<div class="hero {cc} mid">{_arte}<div class="hero-sh"></div><div class="hero-in"><div class="hero-k">Nuestra mejor opción para ti</div>
        <div class="hero-t">{esc(_gl['nombre'])} · {dia_txt(_gp['dia'])}</div>
        <div class="chips"><span class="chip hor">{IL.icono('reloj', 15)}Sal a las {_gp['salir']:02d}:00 · vuelves a las {_gp['volver']:02d}:00</span>
        <span class="chip tmp">{IL.icono('termo', 15)}{_gp['T']:.0f} °C en la laguna</span><span class="chip ok2">{tt}</span></div></div></div>''')
        st.button('Abrir ese plan', icon=':material/arrow_forward:', key='b_mejor', on_click=abrir_plan, args=(_gl['nombre'], _gp['dia']))
    else:
        st.html('<div class="vd rk small"><div class="vd-k">Próximos días</div><div class="vd-t">Ninguna salida segura por ahora</div>'
                '<div class="vd-why1">Vuelve a revisar mañana: el pronóstico se actualiza cada hora.</div></div>')
    dias = sorted({x['dia'] for r_ in RES for x in D.plan_salida(r_, h_ini, h_fin, tmax, vmax)})[:4]
    with st.container(key='cal_grid'):
        for i, r_ in enumerate(ORDEN):
            pl_ = {x['dia']: x for x in D.plan_salida(r_, h_ini, h_fin, tmax, vmax)}
            fila = st.columns([1.15] + [1] * len(dias), vertical_alignment='center')
            _md = mejor_dia(r_)
            _th = IL.escena_svg(r_['nombre'], TR.titulo(_md['tipo'], r_['conf_baja'])[1] if _md else 'rk', None, None, 60, 10, uid=f'th{i}')
            fila[0].html(f'<div class="calname"><div class="thumb">{_th}</div><div>{esc(r_["nombre"])}'
                         f'<span class="note">{r_["altitud"]:.0f} m · {r_["subida_h"]} h de subida</span></div></div>')
            for j, d_ in enumerate(dias):
                x = pl_.get(d_)
                t_, c_ = TR.titulo(x['tipo'] if x else None, r_['conf_baja'])
                hr = f" · sal {x['salir']:02d}:00" if x and x['tipo'] in ('apta', 'dudosa') else ''
                fila[j + 1].button(f"{D.dia_relativo(pd.Timestamp(d_), ref).capitalize()}: {t_}{hr}", key=f'cal_{c_}_{i}_{j}', on_click=abrir_plan, args=(r_['nombre'], d_),
                                   width='stretch', help=f"Abrir el plan de {r_['nombre']} para {dia_txt(d_)}")
    st.caption('Verde: buen día. Amarillo: puedes ir con cuidado. Rojo: mejor otro día. El consejo ya considera lo que nos contaste en tu perfil.')
    pie()


# ====================================================================== MI DIARIO: pasaporte de lagunas
elif modulo == MODULOS[2]:
    cabecera(f'Tu pasaporte de lagunas, {esc(NOMBRE)}' if NOMBRE else 'Tu pasaporte de lagunas',
             'Sella cada laguna que visites, guarda tus recuerdos y llévate una postal.')
    _cod = (st.session_state.get('w_codigo') or '').strip().upper()
    viajes, recuerdos = mis_viajes(_cod), mis_recuerdos(_cod)
    INFO_LAG = {l['nombre']: dict(altitud_m=float(l['altitud_m']), subida_h=float(l['subida_h']), bajada_h=float(l['bajada_h'])) for l in LAGUNAS}
    prox, pend, recs = DI.ordenar(viajes, recuerdos, ref.date())
    est = DI.estadisticas(recuerdos, INFO_LAG)
    fecha_de = {}
    for x in sorted(recuerdos, key=lambda x: str(x.get('fecha_viaje'))):
        fecha_de.setdefault(x.get('laguna'), x.get('fecha_viaje'))

    # --- el pasaporte: un sello por laguna
    sellos = ''
    for i, l in enumerate(sorted(LAGUNAS, key=lambda l: l['altitud_m'])):
        c1, c2 = DI.SELLO_COLOR.get(l['nombre'], ('#1866C0', '#7CC4FF'))
        corto = esc(l['nombre'].replace('Laguna ', ''))
        if l['nombre'] in est['visit']:
            sellos += (f'<div class="sello on" style="--c1:{c1};--c2:{c2};--r:{(-9, 6, -4, 8)[i % 4]}deg;--i:{i}"><em>Pasaporte</em><b>{corto}</b>'
                       f'<span>{esc(DI.fecha_corta(fecha_de[l["nombre"]]))}</span><i>{l["altitud_m"]:,.0f} m</i></div>').replace(',', ' ')
        else:
            sellos += f'<div class="sello off" style="--i:{i}"><b>{corto}</b><i>{l["altitud_m"]:,.0f} m</i><em>Por descubrir</em></div>'.replace(',', ' ')
    pct = 100 * est['visitadas'] / max(est['total'], 1)
    stats = [('bandera', f"{est['visitadas']} de {est['total']}", 'lagunas selladas'),
             ('monte', f"{est['alt_max']:,.0f} m".replace(',', ' ') if est['alt_max'] else '—', 'tu mayor altura'),
             ('reloj', f"{est['horas']:g} h" if est['horas'] else '—', 'caminando'),
             ('nube', str(est['reportes']), 'reportes del clima')]
    st.html(f'''<div class="pas"><div class="pas-h"><div><div class="dk">Mi pasaporte</div>
      <div class="dt">{'¡Pasaporte completo!' if est['visitadas'] == est['total'] else 'Lagunas de la Cordillera Blanca'}</div></div>
      <div class="pas-prog"><span>{est['visitadas']} de {est['total']}</span><div class="pas-bar"><i style="width:{pct:.0f}%"></i></div></div></div>
      <div class="sellos">{sellos}</div>
      <div class="pas-st">{''.join(f'<div><em>{IL.icono(ic, 16)}</em><b>{esc(v)}</b><span>{esc(t)}</span></div>' for ic, v, t in stats)}</div></div>''')

    # --- logros
    lg = DI.logros(recuerdos, viajes, INFO_LAG)
    st.html(f'<div class="sec">Logros · {sum(1 for x in lg if x[3])} de {len(lg)}</div><div class="logros">' + ''.join(
        f'<div class="lg {"on" if ok_ else "off"}" style="--i:{n}"><div class="lg-ic">{IL.icono(ic, 20, "#ffffff" if ok_ else "#8FA3B5")}</div>'
        f'<b>{esc(t)}</b><span>{esc("¡Conseguido!" if ok_ else como)}</span></div>' for n, (ic, t, como, ok_) in enumerate(lg)) + '</div>')

    # --- próximos viajes y visitas por contar
    if prox or pend:
        st.html('<div class="sec">Tus próximas lagunas</div>')
        for n, v in enumerate(prox + pend):
            lag, fecha = v.get('laguna'), str(v.get('fecha_viaje'))[:10]
            dec = v.get('decision') if isinstance(v.get('decision'), str) else '—'
            _dc = 'ok' if dec.startswith('¡Buen') else 'dd' if dec.startswith('Puedes') else 'rk'
            futuro = v['_dias'] > 0
            salir_ = v.get('salir') if isinstance(v.get('salir'), str) else ''
            with st.container(key=f'prox_{n}'):
                st.html(f'''<div class="dhead"><div class="thumb">{IL.escena_svg(lag or "", _dc, None, None, 55, 9, uid=f"p{n}")}</div><div>
                  <div class="dk">{esc(DI.cuenta_atras(v["_dias"]) if v["_dias"] >= 0 else DI.fecha_corta(fecha))}</div><div class="dt">{esc(lag)}</div>
                  <span class="tag {CLASE[{"ok": D.APTO, "dd": D.DUDOSO, "rk": D.NO_APTO}[_dc]]}"><i></i>{esc(dec)}</span>
                  {f'<span class="note"> · sales a las {esc(salir_)}</span>' if salir_ else ''}</div></div>
                  <div class="dx">{'Revisa tu plan la noche anterior: el clima de montaña cambia rápido.' if futuro else '¿Ya fuiste? Cuéntanos cómo te fue y sella tu pasaporte.'}</div>''')
                with st.container(horizontal=True):
                    r_ = POR_NOMBRE.get(lag)
                    if r_ is not None and fecha in {str(x['dia']) for x in D.plan_salida(r_, h_ini, h_fin, tmax, vmax)}:
                        st.button('Ver el plan', icon=':material/open_in_new:', key=f'pv_{n}', on_click=abrir_plan, args=(lag, pd.Timestamp(fecha).date()))
                    if not futuro:
                        if st.button('¡Ya fui! Sellar mi pasaporte', type='primary', icon=':material/approval:', key=f'pf_{n}'):
                            dialogo_recuerdo(lag, fecha)

    # --- recuerdos
    st.html('<div class="sec">Mis recuerdos</div>')
    if not recs:
        st.html('''<div class="dcard empty"><div class="dk">Aún no hay sellos</div><div class="dt">Tu primera laguna te está esperando</div>
        <div class="dx">1. En <b>Mi plan</b> elige laguna y día y pulsa <b>Guardar en mi diario</b>.<br>2. Después de tu visita, vuelve aquí y pulsa
        <b>¡Ya fui!</b>: cuéntanos cómo estaba, sella tu pasaporte y descarga tu <b>postal</b>.<br>3. Cada visita suma <b>logros</b>, y tu reporte ayuda a
        mejorar el pronóstico para otros viajeros.</div></div>''')
    for n, rc in enumerate(recs[:8]):
        lag, fecha = rc.get('laguna'), str(rc.get('fecha_viaje'))[:10]
        info = INFO_LAG.get(lag, dict(altitud_m=0, subida_h=0, bajada_h=0))
        n_est = int(DI._num(rc.get('estrellas')) or 0)
        chips_r = [(ic, DI._txt(rc.get(c_))) for ic, c_ in (('nube', 'cielo'), ('ojo', 'nevados'), ('termo', 'frio'), ('bota', 'esfuerzo')) if DI._txt(rc.get(c_))]
        comp = DI.comparar(rc, pronostico_en(lag, fecha, viajes))
        c1, c2 = DI.SELLO_COLOR.get(lag, ('#1866C0', '#7CC4FF'))
        alt_txt = f"{info['altitud_m']:,.0f}".replace(',', ' ')
        with st.container(key=f'rec_{n}'):
            st.html(f'''<div class="rec"><div class="sello on mini" style="--c1:{c1};--c2:{c2};--r:-8deg"><em>Pasaporte</em><b>{esc((lag or '').replace('Laguna ', ''))}</b>
              <span>{esc(DI.fecha_corta(fecha))}</span></div><div class="rec-tx"><div class="dk">{esc(DI.fecha_corta(fecha))} · {alt_txt} m</div>
              <div class="dt">{esc(lag)}</div><div class="stars">{''.join('<i class="on">★</i>' if k < n_est else '<i>★</i>' for k in range(5))}</div>
              <div class="rec-ch">{''.join(f'<span>{IL.icono(ic, 13, "#0B2545")}{esc(t)}</span>' for ic, t in chips_r)}</div>
              {f'<blockquote>«{esc(DI._txt(rc.get("recuerdo")))}»</blockquote>' if DI._txt(rc.get('recuerdo')) else ''}
              {f'<div class="rec-cmp">{IL.icono("check", 14, "#0E7A50")}{esc(comp)}</div>' if comp else ''}</div></div>''')
            foto_ = st.session_state['postales'].get(DI.clave(lag, fecha))
            png = postal_png(lag, fecha, info['altitud_m'], n_est, DI._txt(rc.get('recuerdo')), NOMBRE, foto_)
            with st.container(horizontal=True):
                if png:
                    st.download_button('Mi postal', png, file_name=f'postal_{(lag or "").replace(" ", "_").lower()}_{fecha}.png', mime='image/png',
                                       icon=':material/photo:', key=f'rp_{n}', type='primary')
                    with st.popover('Ver postal', icon=':material/visibility:'):
                        st.image(png, caption='Tu postal' + ('' if foto_ else ' (súbele una foto la próxima vez que selles una laguna)'))
                pdf_r = DI.recuerdo_pdf(rc, info, png, comp, NOMBRE)
                if pdf_r:
                    st.download_button('Recuerdo en PDF', pdf_r, file_name=f'recuerdo_{(lag or "").replace(" ", "_").lower()}_{fecha}.pdf',
                                       mime='application/pdf', icon=':material/picture_as_pdf:', key=f'rd_{n}')
                st.link_button('Compartir por WhatsApp', 'https://wa.me/?text=' + urllib.parse.quote(
                    f'¡Sellé {lag} ({info["altitud_m"]:.0f} m) en mi pasaporte de lagunas de la Cordillera Blanca! '
                    + ('★' * n_est) + (f' «{DI._txt(rc.get("recuerdo"))}»' if DI._txt(rc.get('recuerdo')) else '')), icon=':material/send:')
    if st.button('Registrar una visita que no guardé antes', icon=':material/add_location_alt:', key='b_rec_libre'):
        dialogo_recuerdo()
    if not _cod and (viajes or recuerdos):
        st.caption('Tu pasaporte solo se guarda mientras tengas la página abierta. Crea tu código en tu perfil (arriba a la derecha) para conservarlo.')

    # --- ¿acertamos?
    df, _origen = db.leer('diario_visitas', SECRETS)
    if df is not None and len(df):
        df['e_mod'] = (df['t_obs'] - df['t_mod']).abs(); df['e_gfs'] = (df['t_obs'] - df['t_gfs']).abs()
        both = df.dropna(subset=['e_mod', 'e_gfs'])
        with st.expander(f'¿Acertamos? Lo que han contado los viajeros ({len(df)} registros)', icon=':material/fact_check:'):
            if len(both):
                k1, k2, k3 = st.columns(3)
                k1.metric('Error de nuestro modelo', f'{both.e_mod.mean():.1f} °C', border=True)
                k2.metric('Error del pronóstico gratuito', f'{both.e_gfs.mean():.1f} °C', border=True)
                k3.metric('Veces que acertamos más', f'{int((both.e_mod < both.e_gfs).sum())} de {len(both)}', border=True)
            vista = df.iloc[::-1][['laguna', 'fecha_hora_lima', 't_obs', 't_mod', 't_gfs']].rename(columns={
                'laguna': 'Laguna', 'fecha_hora_lima': 'Fecha y hora', 't_obs': 'Encontrado (°C)', 't_mod': 'Nuestro modelo (°C)', 't_gfs': 'Pronóstico gratuito (°C)'})
            st.dataframe(vista, hide_index=True, alt='Temperaturas encontradas por los viajeros frente a lo pronosticado', column_config={c_: st.column_config.NumberColumn(format='%.1f') for c_ in vista.columns[2:]})
            st.caption('Con pocos registros esto es solo orientativo, no una validación.')
    pie()


# ====================================================================== CÓMO FUNCIONA: por qué confiar y qué significa para ti
else:
    cabecera('Cómo funciona', 'Por qué este consejo es distinto al de la app del clima de tu celular, y qué significa para tu paseo.')

    # --- 1. cómo armamos tu consejo (3 pasos)
    st.html(f'''<div class="cf-pasos">
      <div class="cf-p p1" style="--i:0"><em>{IL.icono('nube', 22)}</em><span>Paso 1</span><b>Partimos del pronóstico mundial</b>
        <i>El mismo que usan las apps del celular (GFS). Mira la cordillera en cuadros de 27 km: mezcla el valle cálido con los nevados.</i></div>
      <div class="cf-ar">›</div>
      <div class="cf-p p2" style="--i:1"><em>{IL.icono('monte', 22)}</em><span>Paso 2</span><b>Lo afinamos a cada laguna</b>
        <i>Un modelo entrenado con simulaciones de 3 km (WRF, PUCP / AIRE-ANDINO) calcula el clima a la altura real de la laguna.</i></div>
      <div class="cf-ar">›</div>
      <div class="cf-p p3" style="--i:2"><em>{IL.icono('reloj', 22)}</em><span>Paso 3</span><b>Revisamos cada hora de tu caminata</b>
        <i>Deshielo, nubes y lluvia, viento y frío. Con eso te decimos si conviene ir y a qué hora salir.</i></div></div>''')

    # --- 2. tu app frente a nosotros, para tu laguna y tu día
    st.html('<div class="sec">Tu app del celular frente a nosotros</div>')
    nombres = [x['nombre'] for x in ORDEN]
    if st.session_state.get('w_sel_gfs') not in nombres:
        st.session_state['w_sel_gfs'] = st.session_state['sel_p']
    with st.container(horizontal=True, vertical_alignment='bottom', key='cf_sel'):
        r = POR_NOMBRE[st.selectbox('Laguna', nombres, key='w_sel_gfs')]
        plan_c = D.plan_salida(r, h_ini, h_fin, tmax, vmax)
        dias_c = [str(x['dia']) for x in plan_c]
        if st.session_state.get('w_dia_cf') not in dias_c:
            pref_ = st.session_state.get('w_dia_plan')
            st.session_state['w_dia_cf'] = pref_ if pref_ in dias_c else (str(mejor_dia(r)['dia']) if mejor_dia(r) else dias_c[0])
        d_c = st.selectbox('Día', dias_c, key='w_dia_cf', format_func=lambda d_: dia_txt(d_).capitalize())
    p_c = next(x for x in plan_c if str(x['dia']) == d_c)
    apto_c = p_c['tipo'] in ('apta', 'dudosa')
    s_, v_ = (p_c['salir'], p_c['volver']) if apto_c else (8, 14)
    ks = [k_ for k_ in (TR._horas(r, d_c, s_, v_) or TR._horas(r, d_c, h_ini, h_fin)) if D.FUERA not in (int(r['cod_g'][k_]), int(r['cod_m'][k_]))]
    k_ll = TR._horas(r, d_c, p_c['llegar'], p_c['llegar'] + 1) if apto_c else []
    k0c = (k_ll or ks or [0])[0]
    Tg, Tm_ = float(r['Tg'][k0c]), float(r['Tm'][k0c])

    def tira(cod):
        return '<div class="cf-tira">' + ''.join(
            f'<div class="{CLASE[int(cod[k_])]}" title="{r["horas"][k_].strftime("%H:%M")} · {NOM_CORTO[int(cod[k_])]}"><span>{r["horas"][k_].hour:02d}</span></div>' for k_ in ks) + '</div>'
    n_dif = sum(int(r['cod_g'][k_]) != int(r['cod_m'][k_]) for k_ in ks)
    peor_app = [k_ for k_ in ks if int(r['cod_g'][k_]) > int(r['cod_m'][k_])]
    mejor_app = [k_ for k_ in ks if int(r['cod_g'][k_]) < int(r['cod_m'][k_])]
    tramo = f'de {s_:02d}:00 a {v_:02d}:00' + (' (tu caminata)' if apto_c else '')
    st.html(f'''<div class="cf-vs">
      <div class="cf-c app"><div class="cf-k">{IL.icono('nube', 15, '#4A6075')} App del celular · cuadros de 27 km</div>
        <div class="cf-t">{Tg:.0f} °C</div><div class="cf-s">a las {r["horas"][k0c].hour:02d}:00 en la laguna</div>{tira(r['cod_g'])}</div>
      <div class="cf-mid">vs</div>
      <div class="cf-c mod"><div class="cf-k">{IL.icono('monte', 15, '#ffffff')} Nuestro pronóstico · 3 km</div>
        <div class="cf-t">{Tm_:.0f} °C</div><div class="cf-s">a las {r["horas"][k0c].hour:02d}:00 en la laguna</div>{tira(r['cod_m'])}</div></div>
      <div class="note" style="margin:6px 2px 0">Cada cuadrito es una hora {tramo}: verde bien, ámbar con cuidado, rojo mejor no.</div>''')
    cambia = []
    dT_ = Tm_ - Tg
    if dT_ >= 1:
        cambia.append(('termo', f'Arriba hará unos {dT_:.0f} °C más de lo que dice tu app.', 'Con más calor el glaciar se derrite antes: espera más agua y barro, y no te confíes del frío que muestra el celular.'))
    elif dT_ <= -1:
        cambia.append(('termo', f'Arriba hará unos {abs(dT_):.0f} °C más frío de lo que dice tu app.', 'Abrígate más de lo que te sugiere el celular: guantes, gorro y una capa extra.'))
    else:
        cambia.append(('check', 'En temperatura, tu app y nosotros casi coinciden.', 'Aun así, revisa el viento y las nubes: a 4 000 m cambian rápido.'))
    if peor_app:
        cambia.append(('estrella', f'Tu app te habría desanimado en {len(peor_app)} de {len(ks)} horas que nosotros vemos mejor.',
                       'Por mirar la cordillera «en grande», podría hacerte descartar un buen horario.'))
    if mejor_app:
        _, fr_ = TR._frases(r, mejor_app)
        cambia.append(('alerta', f'Tu app no te avisaría de un riesgo en {len(mejor_app)} de {len(ks)} horas.',
                       ('Nosotros vemos: ' + '; '.join(fr_) + '.') if fr_ else 'Nosotros vemos condiciones más difíciles a la altura de la laguna.'))
    if not n_dif:
        cambia.append(('check', 'Ese día ambos darían el mismo consejo hora por hora.', 'Buena señal: cuando dos pronósticos coinciden, puedes ir con más confianza.'))
    uno_de = round(100 / r['pct_horas_distintas']) if r['pct_horas_distintas'] >= 1 else None
    st.html('<div class="cf-cambia"><div class="why-q" style="color:#1866C0">¿Qué cambia para ti?</div>' + ''.join(
        f'<div class="cf-li" style="--i:{n}"><em>{IL.icono(ic, 16)}</em><div><b>{esc(t_)}</b><i>{esc(d_)}</i></div></div>' for n, (ic, t_, d_) in enumerate(cambia))
        + (f'<div class="cf-tot">En todo el pronóstico de {esc(r["nombre"])}, tu app y nosotros daríamos un consejo distinto en <b>1 de cada {uno_de} horas</b> de caminata.</div>' if uno_de else '')
        + '</div>')

    # --- 3. las 4 cosas que revisamos
    st.html('<div class="sec">Las 4 cosas que revisamos en cada hora</div>')
    vk = vmax * 3.6
    factores_ = [
        ('gota', 'Deshielo', 'Con calor, el hielo del glaciar se derrite: el sendero se llena de agua y barro, y caen trozos de hielo cerca del glaciar.',
         f'menos de {tmax:.0f} °C', f'desde {tmax:.0f} °C', f'desde {tmax + D.DESHIELO_FUERTE:.0f} °C'),
        ('nube', 'Nubes y lluvia', 'Cuando el aire está muy húmedo se forman nubes bajas: tapan los nevados y pueden traer lluvia, granizo o nieve.',
         f'humedad bajo {D.RH_NUBES:.0f} %', f'desde {D.RH_NUBES:.0f} %', f'desde {D.RH_LLUVIA:.0f} %'),
        ('viento', 'Viento', 'El viento enfría el cuerpo y hace inestable caminar cerca de bordes y crestas.',
         f'menos de {vk - D.MARGEN_V * 3.6:.0f} km/h', f'cerca de {vk:.0f} km/h', f'más de {vk + D.MARGEN_V * 3.6:.0f} km/h'),
        ('termo', 'Frío', 'Lo que siente tu cuerpo con el viento (sensación térmica). Con mucho frío, manos y pies se entumecen.',
         f'sobre {D.FRIO_CUIDADO:.0f} °C', f'bajo {D.FRIO_CUIDADO:.0f} °C', f'bajo {D.FRIO_FUERTE:.0f} °C'),
    ]
    st.html('<div class="cf-fac">' + ''.join(f'''<div class="cf-f" style="--i:{n}"><div class="cf-fh"><em>{IL.icono(ic, 20)}</em><b>{esc(t_)}</b></div>
        <i>{esc(d_)}</i><div class="cf-esc"><span class="ok">Bien<br><small>{esc(a_)}</small></span><span class="dd">Con cuidado<br><small>{esc(b_)}</small></span>
        <span class="rk">Mejor no<br><small>{esc(c_)}</small></span></div></div>''' for n, (ic, t_, d_, a_, b_, c_) in enumerate(factores_)) + '</div>'
        + f'<div class="note" style="margin-top:8px">Además, tu salida y regreso deben caber entre las {h_ini:02d}:00 y las {h_fin:02d}:00, y el ingreso al parque cierra hacia las '
          f'{D.CIERRE_INGRESO_H}:00. Estos límites son criterios del equipo, no normas oficiales. Puedes cambiarlos en «Mi plan» › «Ver los datos del pronóstico y ajustar límites».</div>')

    # --- 4. los colores y qué hacer
    st.html('<div class="sec">Qué hacer con cada color</div><div class="cf-col">'
            f'<div class="ok"><b>{IL.icono("check", 18)} ¡Buen día para ir!</b><span>Sal a la hora que te decimos. Igual lleva abrigo e impermeable: en montaña siempre puede cambiar.</span></div>'
            f'<div class="dd"><b>{IL.icono("alerta", 18)} Puedes ir, con cuidado</b><span>Algo está cerca del límite. Sal temprano, no te demores arriba y vuelve apenas cambie el clima.</span></div>'
            f'<div class="rk"><b>{IL.icono("bandera", 18)} Mejor otro día</b><span>No hay un horario seguro ese día. Mira «¿Qué día voy?» para encontrar uno en verde.</span></div></div>')

    # --- 5. qué tan seguro es
    st.html('<div class="sec">¿Qué tan seguro es el pronóstico?</div>')
    est_conf = ('baja' if r['conf_baja'] else 'buena')
    st.html(f'''<div class="cf-conf"><div class="cf-h3"><div class="a"><b>Hoy y mañana</b><span>Bastante confiable</span><i style="width:90%"></i></div>
      <div class="m"><b>En 2 o 3 días</b><span>Orientativo</span><i style="width:60%"></i></div>
      <div class="b"><b>En 4 días o más</b><span>Solo una idea general</span><i style="width:30%"></i></div></div>
      <div class="cf-ct"><p>Mientras más lejos está el día, más puede cambiar el pronóstico. Por eso <b>revisa la app la noche antes de salir</b>.</p>
      <p>Además, calculamos el pronóstico con varios modelos a la vez: si no se ponen de acuerdo, te lo avisamos en tu plan. Para {esc(r["nombre"])} ahora la confianza es
      <b>{est_conf}</b>.</p></div></div>''')

    # --- 6. lo que no hace
    st.html(f'''<div class="sec">Lo que esta app no hace</div><div class="cf-no">
      <div>{IL.icono('alerta', 18, '#B4232A')}<span><b>No predice aluviones ni avalanchas.</b> Las alertas oficiales las emiten el IGP y el CENMGEM: respétalas siempre.</span></div>
      <div>{IL.icono('corazon', 18, '#B4232A')}<span><b>No es consejo médico.</b> Si tienes una condición de salud, consulta a tu médico antes de subir.</span></div>
      <div>{IL.icono('bandera', 18, '#B4232A')}<span><b>No reemplaza a un guía.</b> Si no conoces la ruta, ve con una agencia o guía autorizado.</span></div></div>''')

    # --- 7. tu reporte ayuda
    dfo, _ = db.leer('diario_visitas', SECRETS)
    n_rep = 0 if dfo is None else len(dfo)
    with st.container(key='cf_rep'):
        st.html(f'''<div class="cf-rep"><em>{IL.icono('nube', 24)}</em><div><b>Tu reporte hace mejor el pronóstico</b>
          <span>Nuestro modelo aprendió de simulaciones; lo que tú encuentras allá arriba nos dice si acertamos. Ya van <b>{n_rep}</b> reporte{'s' if n_rep != 1 else ''} de viajeros.</span></div></div>''')
        st.button('Contar cómo me fue', icon=':material/approval:', key='b_cf_rep', type='primary', on_click=lambda: st.session_state.update(modulo=MODULOS[2]))

    # --- 8. para curiosos: la comparación técnica
    with st.expander('Para curiosos: la comparación técnica hora a hora y el mapa', icon=':material/science:'):
        h = r['horas']; dT = r['Tm'] - r['Tg']; campo = np.asarray(r['campo'])
        mx = float(max(1.0, np.nanmax(np.abs(dT[campo])) if campo.any() else 1.0))
        k = k0c
        a, b, c, d = st.columns(4)
        a.metric('App gratuita (GFS 27 km)', f"{r['Tg'][k]:.1f} °C", border=True, help=f"{h[k].strftime('%d/%m %H:%M')}")
        b.metric('Nuestro modelo (3 km)', f"{r['Tm'][k]:.1f} °C", border=True, help=f"{h[k].strftime('%d/%m %H:%M')}")
        c.metric('Diferencia media', f"{r['brecha_media']:.1f} °C", border=True, help='En las horas de caminata')
        d.metric('Horas con consejo distinto', f"{r['pct_horas_distintas']:.0f} %", border=True)
        st.html('<h3>Diferencia hora a hora (nuestro modelo − app gratuita)</h3><div class="note" style="margin:-6px 0 6px">Terracota: nuestro modelo es más cálido. Azul: más frío.</div>')
        fig = go.Figure(go.Bar(x=h, y=dT, marker=dict(color=dT, colorscale=ESC_DIV, cmin=-mx, cmax=mx, cmid=0, colorbar=dict(title='°C', thickness=10, len=.8, outlinewidth=0)),
                               hovertemplate='%{x|%a %H:%M}<br>%{y:+.1f} °C<extra></extra>'))
        fig.add_hline(y=0, line=dict(color='#3A5568', width=1))
        fig.update_layout(height=280, margin=dict(l=6, r=6, t=6, b=6), plot_bgcolor='#fff', paper_bgcolor='rgba(0,0,0,0)', bargap=.1, dragmode=False,
                          yaxis=dict(title='°C', gridcolor='#EEF2F5'), xaxis=dict(gridcolor='#EEF2F5', tickformat='%d %b %H h'))
        st.plotly_chart(fig, config={'displayModeBar': False},
                        alt=f"En {r['nombre']}, nuestro modelo difiere en promedio {r['brecha_media']:.1f} °C de la app gratuita en las horas de caminata.")
        st.html(f'<h3>Mapa de la diferencia</h3><div class="note" style="margin:-6px 0 6px">{h[k].strftime("%d/%m %H:%M")} (Lima)</div>')
        Zd = (P[k][..., 1] - 273.15) - malla_gfs_T()[k]; m_ = max(2.0, float(np.nanpercentile(np.abs(Zd), 98)))
        wlat, wlon = np.asarray(M['wlat']), np.asarray(M['wlon'])
        figm = go.Figure([go.Heatmap(z=Zd, x=wlon, y=wlat, zmin=-m_, zmax=m_, zmid=0, colorscale=ESC_DIV, zsmooth='best', hovertemplate='%{z:+.1f} °C<extra></extra>',
                                     colorbar=dict(title='°C', thickness=10, len=.7, outlinewidth=0)),
                          go.Contour(z=np.asarray(M['dem']), x=wlon, y=wlat, showscale=False, hoverinfo='skip', contours=dict(coloring='none', start=1000, end=6500, size=500),
                                     line=dict(color='rgba(40,70,85,.25)', width=.7)),
                          go.Scatter(x=[x['lon'] for x in RES], y=[x['lat'] for x in RES], mode='markers', hoverinfo='text', showlegend=False,
                                     hovertext=[f"{x['nombre']}: {x['Tm'][k] - x['Tg'][k]:+.1f} °C" for x in RES],
                                     marker=dict(size=14, color='#fff', line=dict(color='#14323F', width=2)))])
        figm.update_layout(showlegend=False, height=420, margin=dict(l=2, r=2, t=2, b=2), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#E8F0F2', dragmode='pan',
                           xaxis=dict(range=list(MAPA_LON), showgrid=False, showticklabels=False, constrain='domain'),
                           yaxis=dict(range=list(MAPA_LAT), showgrid=False, showticklabels=False, scaleanchor='x', scaleratio=1, constrain='domain'))
        st.plotly_chart(figm, config={'scrollZoom': True, 'displaylogo': False},
                        alt='Mapa de la diferencia de temperatura entre nuestro modelo y la app gratuita en la Cordillera Blanca.')
        try:
            with open(os.path.join(DIR, 'validacion.json'), encoding='utf-8') as f_:
                pct = json.load(f_).get('pct_horas_decision_distinta')
        except Exception:
            pct = None
        cifra = f'{pct:.0f} %' if isinstance(pct, (int, float)) else '[pendiente]'
        st.caption(f'Modelo: {M["descripcion"]} (redes del envío a Kaggle) entrenadas con simulaciones WRF de 3 km. En la validación, el GFS y el modelo darían un consejo distinto en {cifra} de las horas. '
                   'El modelo imita al WRF, no a observaciones: por eso tu registro en «Mi diario» nos ayuda a comprobarlo. '
                   'Datos: Open-Meteo (GFS). Tiempos de ruta: agencias de turismo de Huaraz. Protección UV: SENAMHI. Normas del parque: SERNANP.')
    pie()


# ====================================================================== botón flotante del asistente (todas las secciones)
with st.container(key='fab'):
    boton_yaku('b_yaku_fab', f'Pregúntale a {AS.NOMBRE_ASISTENTE}', 'primary')

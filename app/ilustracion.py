"""Ilustraciones SVG de cada laguna que cambian con el pronóstico: cielo, sol, nubes, viento y nieve.

No usan imágenes externas (sirven sin conexión y no tienen derechos de autor de terceros). El relieve de cada laguna
es una silueta dibujada a mano alzada a partir de su nombre: es decorativa, no un mapa.
"""
import base64
import json
import os
import random

DIR = os.path.dirname(os.path.abspath(__file__))
FOTOS = os.path.join(DIR, 'static', 'lagunas')

# color del agua (claro, profundo) por laguna; las lagunas glaciares de la Cordillera Blanca son turquesa
AGUA = {
    'Laguna Parón': ('#46E3D3', '#0FA3A3'),
    'Laguna 513': ('#71D6F2', '#1A86BC'),
    'Laguna Palcacocha': ('#93D4C3', '#358C82'),
    'Laguna Safuna Alta': ('#55DCE8', '#1393B2'),
}
CIELO = {   # (arriba, medio, horizonte)
    'ok': ('#2C8FE6', '#86CDFB', '#FFE4BA'),
    'dd': ('#5A93C4', '#AFD0E6', '#F6E6CF'),
    'rk': ('#4E5D72', '#8E9EB0', '#C7D0DA'),
    'nt': ('#14213F', '#2E4373', '#5B6E9C'),
}
PASTO = {'ok': ('#7DBE62', '#4E8F45'), 'dd': ('#86B56B', '#55874B'), 'rk': ('#6F8C66', '#4B6647'), 'nt': ('#3E5A4A', '#2A4034')}


def _semilla(nombre):
    return sum(ord(c) * (i + 1) for i, c in enumerate(nombre))


def _cordillera(rng, base, alto, n, x0=-40, x1=840):
    """Puntos de una silueta de montañas y la lista de cumbres."""
    xs = sorted(rng.uniform(x0, x1) for _ in range(n))
    pts, cumbres = [(x0, base)], []
    for i, x in enumerate(xs):
        y = base - rng.uniform(.55, 1.0) * alto
        pts.append((x, y)); cumbres.append((x, y))
        if i < len(xs) - 1:
            xm = (x + xs[i + 1]) / 2
            pts.append((xm, y + rng.uniform(.25, .5) * (base - y)))
    pts.append((x1, base))
    return pts, cumbres


def _poly(pts):
    return ' '.join(f'{x:.0f},{y:.0f}' for x, y in pts)


def _nieve(x, y, s):
    """Casquete de nieve con borde dentado bajo una cumbre."""
    return _poly([(x, y), (x + 16 * s, y + 22 * s), (x + 9 * s, y + 19 * s), (x + 4 * s, y + 28 * s), (x - 3 * s, y + 20 * s),
                  (x - 9 * s, y + 27 * s), (x - 15 * s, y + 21 * s)])


def _nube(x, y, s, color, op):
    c = ''.join(f'<circle cx="{x + dx * s:.0f}" cy="{y + dy * s:.0f}" r="{r * s:.0f}"/>' for dx, dy, r in
                ((0, 0, 22), (24, -10, 26), (50, 0, 20), (26, 8, 22)))
    dur = 26 + (x % 7) * 3          # cada nube flota a su ritmo, de lado a lado
    return (f'<g fill="{color}" opacity="{op}">{c}<animateTransform attributeName="transform" type="translate" '
            f'values="0 0; {18 * s:.0f} 0; 0 0" dur="{dur}s" repeatCount="indefinite"/></g>')


def clase_cielo(ccls, hora=None):
    if hora is not None and (hora < 6 or hora >= 18):
        return 'nt'
    return ccls if ccls in ('ok', 'dd', 'rk') else 'dd'


def a_img(svg, alt='', cls='scene'):
    """SVG como <img> con data URI: st.html elimina las etiquetas <svg> pero sí muestra imágenes."""
    b64 = base64.b64encode(svg.encode('utf-8')).decode()
    alt_ = alt.replace('"', "'").replace('<', '').replace('>', '')
    return f'<img class="{cls}" src="data:image/svg+xml;base64,{b64}" alt="{alt_}">'


def escena_svg(nombre, ccls='ok', T=None, V=None, RH=None, hora=None, uid='x', titulo=None):
    """Ilustración lista para insertar en HTML (<img>). titulo = texto alternativo; sin título es decorativa."""
    return a_img(_escena(nombre, ccls, T, V, RH, hora, uid), titulo or '')


def _escena(nombre, ccls='ok', T=None, V=None, RH=None, hora=None, uid='x'):
    """SVG 800x300 de la laguna con el tiempo previsto. ccls: ok | dd | rk (consejo); T °C, V m/s, RH %, hora local."""
    cs = clase_cielo(ccls, hora)
    rng = random.Random(_semilla(nombre))
    a1, a2 = AGUA.get(nombre, ('#5ED0E0', '#1890B0')) if cs != 'nt' else ('#2F6F86', '#173F55')
    c1, c2, c3 = CIELO[cs]
    p1, p2 = PASTO[cs]
    u = ''.join(ch for ch in f'{uid}{nombre}' if ch.isalnum())
    lejos, _ = _cordillera(rng, 205, 120, 6)
    cerca, cumbres = _cordillera(rng, 222, 150, 4, 60, 760)
    capa = []
    capa.append(f'<defs><linearGradient id="s{u}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{c1}"/><stop offset=".62" stop-color="{c2}"/>'
                f'<stop offset="1" stop-color="{c3}"/></linearGradient>'
                f'<linearGradient id="w{u}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{a1}"/><stop offset="1" stop-color="{a2}"/></linearGradient>'
                f'<linearGradient id="g{u}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{p1}"/><stop offset="1" stop-color="{p2}"/></linearGradient>'
                f'<radialGradient id="h{u}"><stop offset="0" stop-color="#FFF6C8" stop-opacity=".95"/><stop offset="1" stop-color="#FFF6C8" stop-opacity="0"/></radialGradient></defs>')
    capa.append(f'<rect width="800" height="300" fill="url(#s{u})"/>')
    # sol o luna
    if cs == 'nt':
        capa.append('<circle cx="640" cy="62" r="20" fill="#F4F1DE"/><circle cx="650" cy="56" r="18" fill="' + c1 + '"/>')
        capa.append(''.join(f'<circle cx="{rng.uniform(20, 780):.0f}" cy="{rng.uniform(10, 110):.0f}" r="1.3" fill="#fff" opacity=".8"/>' for _ in range(28)))
    elif cs in ('ok', 'dd'):
        capa.append(f'<circle cx="640" cy="70" r="80" fill="url(#h{u})"/><circle cx="640" cy="70" r="30" fill="#FFD25A"/>')
    # montañas lejanas y cercanas con glaciares
    capa.append(f'<polygon points="{_poly(lejos)}" fill="#A9BFDC" opacity=".85"/>')
    capa.append(f'<polygon points="{_poly(cerca)}" fill="{"#5F7894" if cs != "nt" else "#2F3F5C"}"/>')
    capa.append(''.join(f'<polygon points="{_poly([(x, y), (x - 70, 222), (x - 4, 222)])}" fill="#FFFFFF" opacity=".10"/>' for x, y in cumbres))
    capa.append(''.join(f'<polygon points="{_nieve(x, y, 2.2)}" fill="#FFFFFF" opacity=".96"/>' for x, y in cumbres))
    # laderas de morrena que bajan a la laguna
    capa.append(f'<path d="M-10 300 L-10 200 Q120 190 250 238 L300 300 Z" fill="#8E9B8C"/><path d="M810 300 L810 196 Q680 196 560 240 L510 300 Z" fill="#8A968A"/>')
    # la laguna
    capa.append(f'<path d="M150 246 Q400 214 650 246 Q610 286 400 288 Q190 286 150 246 Z" fill="url(#w{u})"/>')
    capa.append('<path d="M260 256 h90 M430 262 h120 M330 272 h80" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" opacity=".45"/>')
    # primer plano
    capa.append(f'<path d="M-10 300 L-10 276 Q200 262 400 292 Q600 262 810 272 L810 300 Z" fill="url(#g{u})"/>')
    capa.append('<ellipse cx="92" cy="284" rx="22" ry="9" fill="#9AA3A6"/><ellipse cx="712" cy="286" rx="16" ry="7" fill="#A3AAAD"/>')
    # nubes según humedad (y grises si el consejo es «mejor otro día»)
    n_nubes = 0 if RH is None else 0 if RH < 50 else 1 if RH < 75 else 3 if RH < 90 else 5
    if ccls == 'rk':
        n_nubes = max(n_nubes, 3)
    col_n, op_n = ('#FFFFFF', .92) if cs in ('ok', 'dd') else ('#E3E8EE', .85) if cs == 'rk' else ('#7C8CB0', .6)
    sitios = [(560, 74, 1.1), (120, 60, 1.0), (330, 40, .8), (700, 120, .9), (230, 110, .7)]
    capa.append(''.join(_nube(x, y, s, col_n, op_n) for x, y, s in sitios[:n_nubes]))
    # viento
    if V is not None and V >= 5:
        k = 3 if V >= 8 else 2
        capa.append('<g fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" opacity=".75" stroke-dasharray="70 40">'
                    + ''.join(f'<path d="M{60 + 150 * i} {150 + 18 * i} q60 -14 120 0 t70 -16"><animate attributeName="stroke-dashoffset" '
                              f'values="110;0" dur="{1.6 + .4 * i:.1f}s" repeatCount="indefinite"/></path>' for i in range(k)) + '</g>')
    # nieve o escarcha
    if T is not None and T < 0 and (RH or 0) >= 85:
        capa.append('<g>' + ''.join(f'<circle cx="{rng.uniform(0, 800):.0f}" cy="{rng.uniform(0, 260):.0f}" r="{rng.uniform(1.4, 3):.1f}" fill="#fff" opacity=".9"/>'
                                    for _ in range(46))
                    + '<animateTransform attributeName="transform" type="translate" values="0 -30; 8 30" dur="5s" repeatCount="indefinite"/></g>')
    return f'<svg viewBox="0 0 800 300" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">{"".join(capa)}</svg>'


# ------------------------------------------------------------------ fotos reales (opcionales, con su crédito)
def _creditos():
    try:
        with open(os.path.join(FOTOS, 'creditos.json'), encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def foto(nombre):
    """(data_uri, crédito_html) de la foto de la laguna si existe en static/lagunas con su crédito; si no, (None, None)."""
    c = _creditos().get(nombre)
    if not c:
        return None, None
    ruta = os.path.join(FOTOS, c['archivo'])
    if not os.path.exists(ruta):
        return None, None
    with open(ruta, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    cred = (f'Foto: {c["autor"]} · <a href="{c["fuente"]}" target="_blank" rel="noopener">Wikimedia Commons</a> · '
            f'<a href="{c["licencia_url"]}" target="_blank" rel="noopener">{c["licencia"]}</a>')
    return f'data:image/jpeg;base64,{b64}', cred


# ------------------------------------------------------------------ iconos pequeños (trazo) para usar dentro de HTML
_IC = {
    'termo': '<path d="M14 14.8V5a2 2 0 0 0-4 0v9.8a4 4 0 1 0 4 0z"/>',
    'viento': '<path d="M3 8h11a3 3 0 1 0-3-3M3 12h15a3 3 0 1 1-3 3M3 16h8"/>',
    'nube': '<path d="M7 18h10a4 4 0 0 0 .6-7.96A6 6 0 0 0 6.1 11.6 3.5 3.5 0 0 0 7 18z"/>',
    'copo': '<path d="M12 2v20M3.3 7l17.4 10M3.3 17L20.7 7"/>',
    'reloj': '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    'monte': '<path d="M3 20l6-11 4 6 3-4 5 9z"/>',
    'sol': '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    'gota': '<path d="M12 3c3.5 4.5 6 7.6 6 11a6 6 0 0 1-12 0c0-3.4 2.5-6.5 6-11z"/>',
    'mochila': '<path d="M6 8a6 6 0 0 1 12 0v11a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2z"/><path d="M9 8V6a3 3 0 0 1 6 0v2M8 13h8v4H8z"/>',
    'polar': '<path d="M8 3l4 3 4-3 5 4-3 4-2-1v11H8V10l-2 1-3-4z"/><path d="M12 6v15"/>',
    'capas': '<path d="M4 9l8-5 8 5-8 5z"/><path d="M4 14l8 5 8-5"/>',
    'chaqueta': '<path d="M9 3h6l5 4v14h-5V12M9 3L4 7v14h5V12M9 3l3 4 3-4"/>',
    'guantes': '<path d="M7 21v-6l-2-4 1-1 3 3V5a1.5 1.5 0 0 1 3 0v5V3.5a1.5 1.5 0 0 1 3 0V10V5a1.5 1.5 0 0 1 3 0v9a7 7 0 0 1-3 7z"/>',
    'gafas': '<path d="M2 9h20"/><path d="M3.5 9l1 5.5a3 3 0 0 0 5.9-.2L11 11h2l.6 3.3a3 3 0 0 0 5.9.2l1-5.5"/>',
    'crema': '<path d="M8 21h8l-1-13H9z"/><path d="M10 8V4h4v4M12 12v5"/>',
    'botella': '<path d="M10 2h4v3l2 3v12a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2V8l2-3z"/><path d="M8 12h8"/>',
    'bota': '<path d="M5 3h6v8l6 3a3 3 0 0 1 3 3v2H5z"/><path d="M5 19h15v2H5zM11 7h2"/>',
    'estrella': '<path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z"/>',
    'alerta': '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/>',
    'escudo': '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
    'nobano': '<path d="M2 16c2 1.5 4 1.5 6 0s4-1.5 6 0 4 1.5 6 0"/><circle cx="12" cy="9" r="6"/><path d="M8 5l8 8"/>',
    'corazon': '<path d="M12 20s-8-4.6-8-10.5A4.5 4.5 0 0 1 12 7a4.5 4.5 0 0 1 8 2.5C20 15.4 12 20 12 20z"/>',
    'bandera': '<path d="M5 21V4M5 4h11l-2 4 2 4H5"/>',
    'camara': '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
    'ojo': '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    'brujula': '<circle cx="12" cy="12" r="9"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/>',
    'carpa': '<path d="M3 20L12 4l9 16zM12 4v16M9 20l3-6 3 6"/>',
    'pie': '<path d="M5 20h14M8 20l4-14 4 14"/><circle cx="12" cy="4" r="1"/>',
    'cubiertos': '<path d="M7 3v8M5 3v5a2 2 0 0 0 4 0V3M7 11v10M17 3c-2 2-2 6 0 8v10"/>',
    'check': '<path d="M5 12l5 5 9-10"/>',
}


def icono(nombre, tam=18, color='#ffffff'):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{tam}" height="{tam}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{_IC[nombre]}</svg>')
    return a_img(svg, '', 'ic').replace('<img ', f'<img width="{tam}" height="{tam}" ')


def foto_archivo(nombre):
    """(ruta_jpg, crédito en texto) de la foto de la laguna, o (None, None). Para el PDF."""
    c = _creditos().get(nombre)
    if not c:
        return None, None
    ruta = os.path.join(FOTOS, c['archivo'])
    if not os.path.exists(ruta):
        return None, None
    return ruta, f'Foto: {c["autor"]} - Wikimedia Commons - {c["licencia"]}'

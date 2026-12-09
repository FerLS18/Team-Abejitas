"""Diario del viajero como «pasaporte de lagunas»: sellos, logros, recuerdos, postal y PDF de recuerdo.
Funciones puras (sin Streamlit) para poder probarlas solas.
Privacidad: el recuerdo guarda impresiones del paseo (cielo, frío, esfuerzo, nota); nunca datos de salud.
La foto de la postal no se guarda: solo se usa para armar la imagen que descargas."""
import io
import math
import os

import pandas as pd

CIELO = ['Despejado', 'Algunas nubes', 'Nublado', 'Niebla', 'Lluvia o nieve']
NEVADOS = ['Sí, todos', 'A ratos', 'No se veían']
FRIO = ['Mucho frío', 'Frío', 'Agradable', 'Calor']
ESFUERZO = ['Fácil', 'Moderado', 'Muy exigente']
SELLO_COLOR = {'Laguna Parón': ('#0FA3A3', '#46E3D3'), 'Laguna 513': ('#1A86BC', '#71D6F2'),
               'Laguna Palcacocha': ('#358C82', '#93D4C3'), 'Laguna Safuna Alta': ('#1393B2', '#55DCE8')}
MESES = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic']


def fecha_corta(f):
    try:
        d = pd.Timestamp(str(f)[:10])
        return f'{d.day} {MESES[d.month - 1]} {d.year}'
    except Exception:
        return str(f)[:10]


def _txt(x):
    return x if isinstance(x, str) and x.strip() and x.lower() != 'nan' else ''


def _num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ viajes planeados + recuerdos
def clave(lag, fecha):
    return f'{lag}|{str(fecha)[:10]}'


def ordenar(viajes, recuerdos, hoy):
    """Separa en (próximos, pendientes_de_contar, recuerdos). hoy: date."""
    hechos = {clave(x.get('laguna'), x.get('fecha_viaje')) for x in recuerdos}
    vistos, prox, pend = set(), [], []
    for v in viajes:
        k = clave(v.get('laguna'), v.get('fecha_viaje'))
        if k in hechos or k in vistos:
            continue
        vistos.add(k)
        try:
            d = pd.Timestamp(str(v.get('fecha_viaje'))[:10]).date()
        except Exception:
            continue
        (prox if d >= hoy else pend).append(dict(v, _dias=(d - hoy).days))
    prox.sort(key=lambda x: x['_dias'])
    pend.sort(key=lambda x: x['_dias'], reverse=True)
    recs = sorted(recuerdos, key=lambda x: str(x.get('fecha_viaje')), reverse=True)
    return prox, pend, recs


def cuenta_atras(dias):
    return '¡Es hoy!' if dias == 0 else 'Mañana' if dias == 1 else f'Faltan {dias} días'


# ------------------------------------------------------------------ estadísticas y logros
def estadisticas(recuerdos, lagunas):
    """lagunas: {nombre: dict(altitud_m, subida_h, bajada_h)}."""
    visit = {x.get('laguna') for x in recuerdos if x.get('laguna') in lagunas}
    alt = max((lagunas[l]['altitud_m'] for l in visit), default=None)
    horas = sum(lagunas[x['laguna']]['subida_h'] + lagunas[x['laguna']]['bajada_h'] for x in recuerdos if x.get('laguna') in lagunas)
    reportes = sum(1 for x in recuerdos if _txt(x.get('cielo')) or _num(x.get('t_obs')) is not None)
    return dict(visitadas=len(visit), total=len(lagunas), alt_max=alt, horas=horas, reportes=reportes, visit=visit)


def logros(recuerdos, viajes, lagunas):
    """[(icono, título, cómo se gana, logrado)]."""
    est = estadisticas(recuerdos, lagunas)
    hechos = {clave(x.get('laguna'), x.get('fecha_viaje')) for x in recuerdos}
    madrugo = any(_txt(v.get('salir')) and _txt(v.get('salir')) <= '06:00' and clave(v.get('laguna'), v.get('fecha_viaje')) in hechos for v in viajes)
    return [
        ('estrella', 'Primera laguna', 'Cuenta tu primera visita', est['visitadas'] >= 1),
        ('reloj', 'Madrugador', 'Visita una laguna saliendo a las 6:00 o antes', madrugo),
        ('monte', 'Sobre 4 400 m', 'Visita una laguna a más de 4 400 m', bool(est['alt_max'] and est['alt_max'] >= 4400)),
        ('copo', 'Techo andino', 'Llega a una laguna sobre 4 500 m', bool(est['alt_max'] and est['alt_max'] >= 4500)),
        ('ojo', 'Cazador de nevados', 'Cuenta que viste todos los nevados', any(_txt(x.get('nevados')) == NEVADOS[0] for x in recuerdos)),
        ('nube', 'Reportero del clima', 'Cuenta cómo estaba el cielo en 3 visitas', est['reportes'] >= 3),
        ('mochila', 'Viajero precavido', 'Guarda un plan antes de ir', len(viajes) >= 1),
        ('bandera', 'Las 4 lagunas', 'Completa el pasaporte', est['visitadas'] >= est['total'] > 0),
    ]


# ------------------------------------------------------------------ pronóstico frente a lo que encontraste
def cielo_pronostico(rh):
    """Índice en CIELO según la humedad pronosticada (mismos cortes que la app)."""
    return 0 if rh < 75 else 1 if rh < 88 else 2 if rh < 95 else 3


def comparar(rec, pron):
    """pron: dict(T, RH) a la hora de llegada, o None. Devuelve frase o ''."""
    if not pron:
        return ''
    partes = []
    cielo = _txt(rec.get('cielo'))
    if cielo in CIELO:
        i_p, i_r = cielo_pronostico(pron['RH']), CIELO.index(cielo)
        dicho = CIELO[i_p].lower()
        partes.append(f'dijimos «{dicho}» y encontraste «{cielo.lower()}»: ' + ('¡acertamos!' if abs(i_p - i_r) <= 1 else 'esta vez nos equivocamos.'))
    t = _num(rec.get('t_obs'))
    if t is not None:
        dif = t - pron['T']
        partes.append(f'pronosticamos {pron["T"]:.0f} °C y mediste {t:.0f} °C' + (' (casi exacto)' if abs(dif) < 1.5 else f' ({abs(dif):.0f} °C de diferencia)'))
    return ('En el cielo, ' + '; en temperatura, '.join(partes) + '.') if partes else ''


# ------------------------------------------------------------------ postal (imagen para compartir)
def _fuente(tam, negrita=False):
    from PIL import ImageFont
    nombres = (['segoeuib.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf'] if negrita else ['segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf'])
    for n in nombres:
        for base in ('C:/Windows/Fonts', '/usr/share/fonts/truetype/dejavu', '/Library/Fonts', ''):
            try:
                return ImageFont.truetype(os.path.join(base, n) if base else n, tam)
            except OSError:
                continue
    return ImageFont.load_default(size=tam)


def _hex(c):
    c = c.lstrip('#')
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _estrella(d, cx, cy, r, color):
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * .45
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=color)


def postal(laguna, fecha, altitud, estrellas=0, frase='', nombre='', foto=None):
    """PNG 1200x800: foto del viajero (si la sube) o ilustración, con el sello del pasaporte. Devuelve bytes o None."""
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageOps
    except Exception:
        return None
    W, H = 1200, 800
    oscuro, claro = SELLO_COLOR.get(laguna, ('#1866C0', '#7CC4FF'))
    if foto:
        try:
            im = ImageOps.fit(ImageOps.exif_transpose(Image.open(io.BytesIO(foto))).convert('RGB'), (W, H))
        except Exception:
            im = None
    else:
        im = None
    if im is None:   # ilustración: cielo, montañas con nieve y laguna
        im = Image.new('RGB', (W, H))
        d = ImageDraw.Draw(im)
        top, bot = _hex('#2C8FE6'), _hex('#FFE4BA')
        for y in range(H):
            t = y / H
            d.line([(0, y), (W, y)], fill=tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3)))
        d.ellipse([330, 70, 440, 180], fill=(255, 214, 102))
        for pts, col in (([(0, 520), (220, 260), (420, 470), (600, 210), (800, 450), (980, 280), (1200, 500), (1200, 800), (0, 800)], '#5B6B88'),
                         ([(0, 600), (260, 380), (480, 560), (700, 330), (940, 560), (1200, 420), (1200, 800), (0, 800)], '#3F4E66')):
            d.polygon(pts, fill=col)
        for cx, cy in ((600, 210), (980, 280), (220, 260), (700, 330)):
            d.polygon([(cx, cy), (cx - 60, cy + 70), (cx - 20, cy + 55), (cx, cy + 80), (cx + 25, cy + 52), (cx + 62, cy + 72)], fill='#FFFFFF')
        d.ellipse([140, 560, 1060, 760], fill=claro)
        d.ellipse([260, 600, 940, 730], fill=oscuro)
        d.rectangle([0, 700, W, H], fill='#2F6B4F')
    # degradado oscuro abajo para leer el texto
    sombra = Image.new('L', (1, H))
    for y in range(H):
        sombra.putpixel((0, y), int(max(0, (y - H * .45) / (H * .55)) * 215))
    negro = Image.new('RGB', (W, H), (8, 24, 44))
    im = Image.composite(negro, im, sombra.resize((W, H)))
    d = ImageDraw.Draw(im)
    # marco blanco de postal
    d.rectangle([14, 14, W - 15, H - 15], outline=(255, 255, 255), width=6)
    # textos
    f_k, f_t, f_s, f_q = _fuente(26, True), _fuente(78, True), _fuente(32), _fuente(30)
    d.text((60, 50), 'RAHU', font=_fuente(34, True), fill=(255, 255, 255))
    d.text((60, H - 300), 'SALUDOS DESDE LA CORDILLERA BLANCA', font=f_k, fill=_hex(claro))
    d.text((56, H - 262), laguna, font=f_t, fill=(255, 255, 255))
    d.text((60, H - 160), f'{altitud:,.0f} m de altura  ·  {fecha_corta(fecha)}'.replace(',', ' ') + (f'  ·  {nombre}' if nombre else ''),
           font=f_s, fill=(230, 240, 248))
    for k in range(5):
        _estrella(d, 78 + k * 46, H - 88, 19, (255, 182, 39) if k < estrellas else (255, 255, 255, 90) if False else (120, 140, 160))
    if frase:
        frase = frase.strip().replace('\n', ' ')
        frase = frase if len(frase) <= 70 else frase[:68].rstrip() + '…'
        d.text((330, H - 106), f'«{frase}»', font=f_q, fill=(255, 255, 255))
    # sello circular del pasaporte
    sello = Image.new('RGBA', (260, 260), (0, 0, 0, 0))
    s = ImageDraw.Draw(sello)
    s.ellipse([6, 6, 254, 254], outline=_hex(claro) + (255,), width=8)
    s.ellipse([26, 26, 234, 234], outline=(255, 255, 255, 230), width=3)
    f1, f2, f3 = _fuente(22, True), _fuente(44, True), _fuente(20, True)
    corto = laguna.replace('Laguna ', '').upper()
    for txt, f, y in (('PASAPORTE', f1, 70), (corto, f2 if len(corto) <= 8 else _fuente(30, True), 108), (fecha_corta(fecha).upper(), f3, 168)):
        w = s.textlength(txt, font=f)
        s.text(((260 - w) / 2, y), txt, font=f, fill=(255, 255, 255, 240))
    sello = sello.rotate(-12, resample=Image.BICUBIC)
    im.paste(sello, (W - 310, 50), sello)
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return buf.getvalue()


# ------------------------------------------------------------------ PDF de recuerdo (una página)
def recuerdo_pdf(rec, laguna_info, postal_png=None, comparacion='', nombre=''):
    """Recuerdo de la visita en una página: postal, estrellas, cómo estaba y lo que más te gustó."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from xml.sax.saxutils import escape
    except Exception:
        return None
    C = colors.HexColor
    W = A4[0] - 3 * cm
    lag = rec.get('laguna', '')
    oscuro, claro = SELLO_COLOR.get(lag, ('#1866C0', '#7CC4FF'))
    st = lambda n, **k: ParagraphStyle(n, **dict(dict(fontName='Helvetica', fontSize=10.5, leading=14, textColor=C('#0B2545')), **k))
    el = []
    cab = Table([[Paragraph('MI PASAPORTE RAHU - LAGUNAS DE LA CORDILLERA BLANCA', st('k', fontName='Helvetica-Bold', fontSize=8.5, textColor=C('#D9FBF8')))],
                 [Paragraph(escape(f'Mi visita a {lag}'), st('t', fontName='Helvetica-Bold', fontSize=24, leading=28, textColor=colors.white))],
                 [Paragraph(escape(f"{fecha_corta(rec.get('fecha_viaje'))} - {laguna_info.get('altitud_m', 0):.0f} m de altura" + (f' - {nombre}' if nombre else '')),
                            st('s', textColor=colors.white))]], colWidths=[W])
    cab.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C(oscuro)), ('LEFTPADDING', (0, 0), (-1, -1), 14), ('TOPPADDING', (0, 0), (0, 0), 12),
                             ('BOTTOMPADDING', (0, -1), (-1, -1), 12), ('ROUNDEDCORNERS', [10, 10, 10, 10])]))
    el += [cab, Spacer(1, 10)]
    if postal_png:
        el += [Image(io.BytesIO(postal_png), width=W, height=W * 2 / 3), Spacer(1, 10)]
    n = int(_num(rec.get('estrellas')) or 0)
    filas = [['Calificación', ('*' * n + '-' * (5 - n)) + f'  ({n} de 5)' if n else 'Sin calificar']]
    for et, campo in (('Cielo', 'cielo'), ('Nevados', 'nevados'), ('Frío', 'frio'), ('Esfuerzo', 'esfuerzo')):
        if _txt(rec.get(campo)):
            filas.append([et, _txt(rec.get(campo))])
    t = Table([[Paragraph(f'<b>{escape(a)}</b>', st('a')), Paragraph(escape(b), st('b'))] for a, b in filas], colWidths=[W * .28, W * .72])
    t.setStyle(TableStyle([('ROWBACKGROUNDS', (0, 0), (-1, -1), [C('#F2F8FB'), colors.white]), ('LINEBEFORE', (0, 0), (0, -1), 4, C(claro)),
                           ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    el.append(t)
    if _txt(rec.get('recuerdo')):
        q = Table([[Paragraph(f'<b>Lo que más me gustó</b><br/>«{escape(_txt(rec.get("recuerdo")))}»', st('q', fontSize=12, leading=16))]], colWidths=[W])
        q.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C('#FFF6E5')), ('LINEBEFORE', (0, 0), (0, -1), 4, C('#FFB627')),
                               ('LEFTPADDING', (0, 0), (-1, -1), 12), ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 9)]))
        el += [Spacer(1, 10), q]
    if comparacion:
        el += [Spacer(1, 10), Paragraph(f'<b>Pronóstico frente a lo que encontraste:</b> {escape(comparacion)}', st('c', fontSize=9.5, textColor=C('#4A6075')))]
    el += [Spacer(1, 14), Paragraph('Tu reporte ayuda a que el pronóstico sea mejor para los próximos viajeros. ¡Gracias!',
                                     st('g', fontSize=9, textColor=C('#4A6075')))]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                      title=f'Mi visita a {lag}').build(el)
    return buf.getvalue()

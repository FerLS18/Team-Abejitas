"""Genera el PDF del plan del día (una página: plan, implementos, precauciones, advertencias futuras y resumen de lagunas)."""
import io

from xml.sax.saxutils import escape


def _limpia(t):
    """Helvetica solo cubre Latin-1: se reemplazan signos que no están."""
    return str(t).replace('\u202f', ' ').replace('\xa0', ' ').replace('−', '-').replace('→', '>').replace('≥', '>=').replace('·', '-').replace('–', '-').replace('—', '-')


def generar_pdf(titulo, subtitulo, bloques):
    """bloques: lista de (tipo, contenido). tipo = 'h' encabezado, 'p' párrafo, 'li' lista de textos, 'tabla' (filas), 'pie' nota pequeña.
    Devuelve bytes del PDF o None si falta reportlab."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except Exception:
        return None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm, title=_limpia(titulo))
    ss = getSampleStyleSheet()
    azul, pizarra = colors.HexColor('#14587A'), colors.HexColor('#0B2A3D')
    t1 = ParagraphStyle('t1', parent=ss['Title'], fontName='Helvetica-Bold', fontSize=20, textColor=pizarra, alignment=0, spaceAfter=2)
    t2 = ParagraphStyle('t2', parent=ss['Normal'], fontSize=10, textColor=colors.HexColor('#3A5568'), spaceAfter=8)
    h = ParagraphStyle('h', parent=ss['Heading2'], fontName='Helvetica-Bold', fontSize=12, textColor=azul, spaceBefore=8, spaceAfter=3)
    p = ParagraphStyle('p', parent=ss['Normal'], fontSize=10, leading=13)
    li = ParagraphStyle('li', parent=p, leftIndent=12, bulletIndent=2)
    pie = ParagraphStyle('pie', parent=ss['Normal'], fontSize=7.5, leading=9.5, textColor=colors.HexColor('#5B7587'))
    el = [Paragraph(escape(_limpia(titulo)), t1), Paragraph(escape(_limpia(subtitulo)), t2)]
    for tipo, c in bloques:
        if tipo == 'h':
            el.append(Paragraph(escape(_limpia(c)), h))
        elif tipo == 'p':
            el.append(Paragraph(escape(_limpia(c)), p))
        elif tipo == 'pie':
            el.append(Paragraph(escape(_limpia(c)), pie))
        elif tipo == 'li':
            for x in c:
                el.append(Paragraph(escape(_limpia(x)), li, bulletText='-'))
        elif tipo == 'tabla':
            data = [[Paragraph(escape(_limpia(x)), ParagraphStyle('c', parent=p, fontSize=8.5, leading=10.5)) for x in fila] for fila in c]
            tb = Table(data, hAlign='LEFT', repeatRows=1)
            tb.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E3F7FA')), ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#CDD9E0')),
                                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
            el.append(tb)
        el.append(Spacer(1, 2))
    doc.build(el)
    return buf.getvalue()


# =====================================================================  GUÍA DE VIAJE A COLOR (para llevar sin conexión)
PALETA = {'ok': ('#16A970', '#E8F8F0', '#0E6B47'), 'dd': ('#F29E1F', '#FFF4E0', '#8A5300'), 'rk': ('#E5484D', '#FFECEC', '#9E1C22')}
NOMBRE_CLS = {'ok': 'Buen momento', 'dd': 'Con cuidado', 'rk': 'Mejor no'}


def _h(x):
    return 'cerca de 1 hora' if x <= 1 else f'unas {x:g} horas'


def generar_guia(d):
    """Guía de viaje en PDF, a color y en lenguaje sencillo. `d` es un dict armado por la app (ver app.datos_guia).
    Devuelve bytes o None si falta reportlab."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (CondPageBreak, Flowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
    except Exception:
        return None
    C = colors.HexColor
    DEEP, MUT, LINE = C('#0B2545'), C('#4A6075'), C('#DCE6F0')
    W = A4[0] - 3 * cm
    L = lambda t: escape(_limpia(t))

    def st(nombre, **k):
        base = dict(fontName='Helvetica', fontSize=10, leading=13.2, textColor=DEEP)
        base.update(k)
        return ParagraphStyle(nombre, **base)
    s_p, s_mut = st('p'), st('mut', fontSize=8.6, leading=11, textColor=MUT)
    s_b = st('b', fontName='Helvetica-Bold')
    s_cell = st('cell', fontSize=9, leading=11.6)
    s_cellb = st('cellb', fontName='Helvetica-Bold', fontSize=9.6, leading=12)
    s_w = st('w', textColor=colors.white, fontSize=9, leading=11.5)
    s_wb = st('wb', fontName='Helvetica-Bold', textColor=colors.white, fontSize=10, leading=12.5)

    def P(t, s=s_p):
        return Paragraph(t, s)

    class Casilla(Flowable):
        """Casilla vacía para marcar con lapicero."""
        def __init__(self, color, lado=10):
            super().__init__(); self.color, self.lado = color, lado
        def wrap(self, *a):
            return self.lado, self.lado + 2
        def draw(self):
            c = self.canv; c.setStrokeColor(C(self.color)); c.setFillColor(colors.white); c.setLineWidth(1.4)
            c.roundRect(0, 0, self.lado, self.lado, 2, stroke=1, fill=1)

    punto = lambda color, tam=9: f'<font color="{color}" size="{tam + 4}">•</font>'

    def seccion(num, titulo, sub=None, color='#1866C0'):
        """Encabezado de sección con número en círculo de color."""
        n = Table([[P(f'<b>{num}</b>', st('n', fontName='Helvetica-Bold', fontSize=12, textColor=colors.white, alignment=TA_CENTER)),
                    P(f'<b>{L(titulo)}</b>' + (f'<br/><font size="8.6" color="#4A6075">{L(sub)}</font>' if sub else ''),
                      st('h', fontName='Helvetica-Bold', fontSize=13.5, leading=16, textColor=DEEP))]], colWidths=[0.85 * cm, W - 0.85 * cm])
        n.setStyle(TableStyle([('BACKGROUND', (0, 0), (0, 0), C(color)), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('ROUNDEDCORNERS', [6, 6, 6, 6]),
                               ('LEFTPADDING', (1, 0), (1, 0), 9), ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
        return [Spacer(1, 10), n, Spacer(1, 6)]

    def caja(filas, fondo, borde, anchos=None, pad=7):
        t = Table(filas, colWidths=anchos or [W])
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C(fondo)), ('LINEBEFORE', (0, 0), (0, -1), 4, C(borde)),
                               ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), pad + 2), ('RIGHTPADDING', (0, 0), (-1, -1), pad),
                               ('TOPPADDING', (0, 0), (-1, -1), 1.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5),
                               ('TOPPADDING', (0, 0), (-1, 0), pad - 1), ('BOTTOMPADDING', (0, -1), (-1, -1), pad)]))
        return t

    def check(items, color, con_por=True):
        """Lista para marcar: casilla + texto (+ por qué)."""
        filas = []
        for it in items:
            tit, por = (it if isinstance(it, (tuple, list)) else (it, ''))
            filas.append([Casilla(color), P(f'<b>{L(tit)}</b>' + (f'<br/><font color="#4A6075">{L(por)}</font>' if por and con_por else ''), s_cell)])
        t = Table(filas, colWidths=[0.75 * cm, W - 0.75 * cm])
        t.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEBELOW', (0, 0), (-1, -2), .4, LINE),
                               ('TOPPADDING', (0, 0), (-1, -1), 3.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5), ('LEFTPADDING', (0, 0), (-1, -1), 6),
                               ('TOPPADDING', (0, 0), (0, -1), 5)]))
        return t

    def vinetas(items, color):
        return [P(f'{punto(color)}&nbsp;&nbsp;{L(x)}', st('li', leftIndent=11, firstLineIndent=-11, spaceAfter=1.5))
                for x in items]

    el = []
    cls = d['cls']; c_fuerte, c_suave, c_osc = PALETA[cls]

    # ---------- portada: banda de color
    banda = Table([[P('RAHU - GUÍA DE VIAJE - CORDILLERA BLANCA, HUARAZ', st('k', fontName='Helvetica-Bold', fontSize=8.5, textColor=C('#BFF4F2')))],
                   [P(L(f"Mi visita a {d['laguna']}"), st('t', fontName='Helvetica-Bold', fontSize=24, leading=28, textColor=colors.white))],
                   [P(L(d['subtitulo']), st('s', fontSize=10.5, leading=14, textColor=colors.white))]], colWidths=[W])
    banda.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C('#0B5E8A')), ('LEFTPADDING', (0, 0), (-1, -1), 14),
                               ('TOPPADDING', (0, 0), (0, 0), 12), ('BOTTOMPADDING', (0, -1), (-1, -1), 12), ('ROUNDEDCORNERS', [10, 10, 10, 10])]))
    el.append(banda)
    if d.get('foto'):
        try:
            img = Image(d['foto'], width=W, height=W * 0.32)
            img._restrictSize(W, 5.2 * cm)
            el += [Spacer(1, 6), img, P(L(d.get('credito', '')), st('cr', fontSize=7, textColor=MUT, alignment=TA_CENTER))]
        except Exception:
            pass
    el.append(Spacer(1, 8))

    # ---------- veredicto
    ver = [[P(f'<font size="9" color="{c_osc}"><b>NUESTRO CONSEJO PARA {L(d["dia_txt"]).upper()}</b></font>', s_p)],
           [P(f'<font color="{c_fuerte}" size="24">•</font>&nbsp;<b>{L(d["consejo"])}</b>',
              st('v', fontName='Helvetica-Bold', fontSize=19, leading=30, spaceAfter=4, textColor=C(c_osc)))],
           [P('<b>¿Por qué?</b>', st('pq', fontSize=10, textColor=C(c_osc)))]]
    ver += [[x] for x in vinetas(d['porque'], c_fuerte)]
    el.append(caja(ver, c_suave, c_fuerte, pad=9))
    el.append(Spacer(1, 4))
    el.append(P('<b>Cómo leer los colores de esta guía:</b> &nbsp;' + ' &nbsp; '.join(
        f'{punto(PALETA[k][0])} {NOMBRE_CLS[k]}' for k in ('ok', 'dd', 'rk')), s_mut))

    # ---------- 1. tu día
    el += seccion(1, 'Tu día, paso a paso', 'Las horas son de Perú (hora de Lima). Sal puntual: el clima suele empeorar después del mediodía.', '#F2683A')
    if d.get('pasos'):
        colores = ['#F2683A', '#0C9C9F', '#1A62C2', '#7A55F0']
        celdas = [[[P(f'<b>{L(n_).upper()}</b>', st('pa1', fontSize=8, leading=10, textColor=colors.white)),
                    P(f'<b>{L(h_)}</b>', st('pa2', fontName='Helvetica-Bold', fontSize=21, leading=26, textColor=colors.white)),
                    P(L(t_), st('pa3', fontSize=8.4, leading=10.5, textColor=colors.white))] for h_, n_, t_ in d['pasos']]]
        tp = Table(celdas, colWidths=[W / len(d['pasos'])] * len(d['pasos']))
        tp.setStyle(TableStyle([('BACKGROUND', (i, 0), (i, 0), C(colores[i % 4])) for i in range(len(d['pasos']))]
                               + [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEAFTER', (0, 0), (-2, 0), 3, colors.white),
                                  ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 9), ('LEFTPADDING', (0, 0), (-1, -1), 9)]))
        el.append(tp)
    else:
        alt_ = d.get('alternativa')
        el.append(caja([[P('<b>Ese día no hay un horario que recomendemos.</b> '
                           + (f'<b>Mejor ve {L(alt_[0])}</b>: sal a las <b>{L(alt_[1])}</b> y estarás de vuelta a las <b>{L(alt_[2])}</b> ({L(alt_[3])}). ' if alt_ else '')
                           + 'Todos los días están en la tabla de la sección 7.', s_cell)]],
                       PALETA['rk'][1], PALETA['rk'][0]))
    if d.get('tramos'):
        el.append(Spacer(1, 8))
        el.append(P('<b>Cómo cambia el clima en la laguna durante el día</b>', s_b)); el.append(Spacer(1, 3))
        fila = []
        for n_, h_, c_, f_ in d['tramos']:
            fila.append(P(f'<font color="{PALETA[c_][2]}"><b>{L(n_)}</b> ({L(h_)}) - {NOMBRE_CLS[c_]}</font><br/>{L(f_)}', s_cell))
        tt = Table([fila], colWidths=[W / len(fila)] * len(fila))
        tt.setStyle(TableStyle([x for i, (_, _, c_, _) in enumerate(d['tramos'])
                                for x in (('BACKGROUND', (i, 0), (i, 0), C(PALETA[c_][1])), ('LINEABOVE', (i, 0), (i, 0), 3, C(PALETA[c_][0])))]
                               + [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEAFTER', (0, 0), (-2, 0), 3, colors.white),
                                  ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
        el.append(tt)

    # ---------- 2. cómo se sentirá
    el += seccion(2, 'Cómo se sentirá allá arriba', f"A la hora de llegada, a {d['altitud']:.0f} metros de altura.", '#0C9C9F')
    tonos = [('#E4F0FF', '#1F5FD0'), ('#E2F8F7', '#0A8F99'), ('#EAF2FF', '#3B82F6'), ('#F0EBFF', '#6D4AE8')]
    tiles = [P(f'<font color="{tonos[i % 4][1]}"><b>{L(t_)}</b></font><br/>{L(f_)}', s_cell) for i, (t_, f_) in enumerate(d['escena'])]
    filas = [tiles[i:i + 2] + ([''] if len(tiles[i:i + 2]) == 1 else []) for i in range(0, len(tiles), 2)]
    te = Table(filas, colWidths=[W / 2] * 2)
    te.setStyle(TableStyle([('BACKGROUND', (i % 2, i // 2), (i % 2, i // 2), C(tonos[i % 4][0])) for i in range(len(tiles))]
                           + [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEAFTER', (0, 0), (0, -1), 4, colors.white), ('LINEBELOW', (0, 0), (-1, -2), 4, colors.white),
                              ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 8), ('LEFTPADDING', (0, 0), (-1, -1), 9)]))
    el.append(te)

    # ---------- 3. antes de salir
    el.append(CondPageBreak(6 * cm))
    el += seccion(3, 'Antes de salir', 'Marca cada casilla con un lapicero o en tu mente.', '#1A62C2')
    el.append(check(d['antes'], '#1A62C2'))

    # ---------- 4. mochila
    el.append(CondPageBreak(8 * cm))
    el += seccion(4, 'Tu mochila', 'Armada con el pronóstico de ese día. El porqué va debajo de cada cosa.', '#E8408A')
    col_g = {'Especial para ti': ('#7A55F0', '#F3EEFF'), 'Abrigo': ('#1F5FD0', '#EAF2FF'), 'Sol': ('#E0700F', '#FFF3E6'), 'Camino': ('#0A8F99', '#E4F7F6')}
    for g_, items in d['mochila']:
        fuerte, suave = col_g.get(g_, ('#1866C0', '#EEF3F8'))
        cab = Table([[P(f'<b>{L(g_).upper()}</b>', st('gh', fontName='Helvetica-Bold', fontSize=9, textColor=colors.white))]], colWidths=[W])
        cab.keepWithNext = True
        cab.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C(fuerte)), ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
        cuerpo = check(items, fuerte)
        cuerpo.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C(suave))]))
        el += [cab, cuerpo, Spacer(1, 6)]

    # ---------- 5. qué verás
    el.append(CondPageBreak(7 * cm))
    el += seccion(5, 'Qué verás y qué hacer allá', f"Subida: {_h(d['subida_h'])}. Bajada: {_h(d['bajada_h'])} (según agencias de Huaraz).", '#0C9C9F')
    el += vinetas(d['visita'], '#0C9C9F')

    # ---------- 6. seguridad
    el.append(CondPageBreak(7 * cm))
    el += seccion(6, 'Tu seguridad', 'Lee esto antes de subir. Esta guía no es consejo médico.', '#E5484D')
    import consejos as C_
    usam = next(c for c in C_.CONTACTOS if c.get('principal'))
    guias = [c for c in C_.CONTACTOS if not c.get('principal') and len(c['tel']) > 3]
    emer = [[P('<b>EN UNA EMERGENCIA</b>  (guarda estos números en tu celular antes de salir: arriba casi no hay señal)', s_wb), '', ''],
            [[P(f'<b>{L(usam["tel"])}</b>', st('usamt', fontName='Helvetica-Bold', textColor=colors.white, fontSize=24, leading=28)),
              P(f'<b>{L(usam["nombre"])}</b>: {L(usam["para"])}', st('usam', textColor=colors.white, fontSize=9.5, leading=13))], '', ''],
            [P('<font size="20"><b>105</b></font><br/>Policía Nacional', s_w), P('<font size="20"><b>106</b></font><br/>SAMU (ambulancia)', s_w),
             P('<font size="20"><b>116</b></font><br/>Bomberos', s_w)],
            [P(' · '.join(f'<b>{L(c["nombre"])}: {L(c["tel"])}</b>' for c in guias) + '. 105, 106 y 116 son gratis desde cualquier celular.',
               st('gu', textColor=colors.white, fontSize=8.8, leading=11.5)), '', ''],
            [P('<b>Anota tus contactos aquí</b> (antes de salir):', st('an0', fontSize=9, textColor=colors.white)), '', ''],
            [P(f'{x}<br/><br/>______________________', st('an', fontSize=9, leading=11, textColor=colors.white)) for x in ('Mi hotel', 'Mi agencia o guía', 'Persona de confianza')]]
    te_ = Table(emer, colWidths=[W / 3] * 3)
    te_.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), C('#B4232A')), ('SPAN', (0, 0), (-1, 0)), ('SPAN', (0, 1), (-1, 1)),
                             ('SPAN', (0, 3), (-1, 3)), ('SPAN', (0, 4), (-1, 4)), ('BACKGROUND', (0, 1), (-1, 1), C('#8E1B21')),
                             ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 5),
                             ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('ROUNDEDCORNERS', [8, 8, 8, 8]), ('TOPPADDING', (0, 1), (-1, 1), 8),
                             ('BOTTOMPADDING', (0, 1), (-1, 1), 9), ('TOPPADDING', (0, 3), (-1, 3), 9), ('TOPPADDING', (0, 4), (-1, 4), 12)]))
    el.append(KeepTogether([te_])); el.append(Spacer(1, 8))

    if d['prec_dia']:
        el.append(caja([[P('<b>Para este día</b>', st('x', fontName='Helvetica-Bold', textColor=C('#9E1C22')))]] + [[x] for x in vinetas(d['prec_dia'], '#E5484D')],
                       '#FFECEC', '#E5484D')); el.append(Spacer(1, 5))
    if d['prec_ti']:
        el.append(caja([[P('<b>Para ti, por lo que nos contaste</b>', st('x2', fontName='Helvetica-Bold', textColor=C('#4C31C2')))]] + [[x] for x in vinetas(d['prec_ti'], '#7A55F0')],
                       '#F3EEFF', '#7A55F0')); el.append(Spacer(1, 5))
    el.append(caja([[P('<b>Siempre en el Parque Nacional Huascarán</b>', st('x3', fontName='Helvetica-Bold', textColor=C('#0A6E76')))]] + [[x] for x in vinetas(d['prec_siempre'], '#0FB5BA')],
                   '#E4F7F6', '#0FB5BA'))
    el.append(Spacer(1, 8))
    tit_clima = [P('<b>Si el clima cambia en el camino</b>', s_b), Spacer(1, 3)]
    tc = Table([[P('<b>Si ves...</b>', s_w), P('<b>Haz esto</b>', s_w)]] + [[P(f'<b>{L(a)}</b>', s_cell), P(L(b), s_cell)] for a, b in d['clima']],
               colWidths=[W * .32, W * .68])
    tc.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), C('#0B5E8A')), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [C('#FFFFFF'), C('#F2F7FB')]),
                            ('GRID', (0, 0), (-1, -1), .4, LINE), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
    el.append(KeepTogether(tit_clima + [tc]))
    el.append(Spacer(1, 8))
    alt = Table([[P('<b>Mal de altura leve</b>', s_wb), P('<b>Señales graves: baja YA</b>', s_wb)],
                 [vinetas(d['altura_leve'], '#F29E1F'), vinetas(d['altura_grave'], '#E5484D')]], colWidths=[W / 2, W / 2])
    alt.setStyle(TableStyle([('BACKGROUND', (0, 0), (0, 0), C('#F29E1F')), ('BACKGROUND', (1, 0), (1, 0), C('#E5484D')),
                             ('BACKGROUND', (0, 1), (0, 1), C('#FFF4E0')), ('BACKGROUND', (1, 1), (1, 1), C('#FFECEC')),
                             ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEAFTER', (0, 0), (0, -1), 4, colors.white),
                             ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('LEFTPADDING', (0, 0), (-1, -1), 8)]))
    el.append(KeepTogether([alt]))
    el.append(Spacer(1, 8))
    tit_rem = [P('<b>Si te sientes mal o te falta algo</b>', s_b), P(L(C_.AVISO_REMEDIOS), s_mut), Spacer(1, 3)]
    tr_ = Table([[P('<b>Si...</b>', s_w), P('<b>Haz esto (con lo que tengas a mano)</b>', s_w)]] +
                [[P(f'<b>{L(r_["titulo"])}</b>', s_cell), P(L(r_["por"]), s_cell)] for r_ in C_.REMEDIOS], colWidths=[W * .3, W * .7], repeatRows=1)
    tr_.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), C('#0E9F6E')), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [C('#FFFFFF'), C('#EEFAF4')]),
                             ('GRID', (0, 0), (-1, -1), .4, LINE), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
    el.append(CondPageBreak(6 * cm)); el += tit_rem; el.append(tr_); el.append(Spacer(1, 8))
    el.append(KeepTogether([caja([[P('<b>Si hay un accidente</b>', st('acc', fontName='Helvetica-Bold', textColor=C('#9E1C22')))]] +
                                 [[P(f'<b>{i + 1}.</b> {L(t_)}', s_cell)] for i, t_ in enumerate(C_.SI_ACCIDENTE)] +
                                 [[P(f'<b>{L(C_.SENALES_GRAVES)}</b>', st('sg', fontSize=9, leading=11.6, textColor=C('#9E1C22')))]], '#FFECEC', '#E5484D')]))
    el.append(Spacer(1, 8))
    # ---------- 7. próximos días
    el.append(CondPageBreak(6 * cm))
    el += seccion(7, f"Los próximos días en {d['laguna']}", 'Si el día que elegiste no conviene, busca uno en verde.', '#7A55F0')
    filas = [[P('<b>Día</b>', s_w), P('<b>Consejo</b>', s_w), P('<b>Horario sugerido</b>', s_w)]]
    estilo = [('BACKGROUND', (0, 0), (-1, 0), C('#4C31C2')), ('GRID', (0, 0), (-1, -1), .4, LINE), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
              ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]
    for i, (dia_, cons_, c_, sal_) in enumerate(d['proximos'], start=1):
        filas.append([P(f'<b>{L(dia_)}</b>', s_cell), P(f'{punto(PALETA[c_][0], 5)} <font color="{PALETA[c_][2]}"><b>{L(cons_)}</b></font>', s_cell),
                      P(L(sal_), s_cell)])
        estilo.append(('BACKGROUND', (1, i), (1, i), C(PALETA[c_][1])))
    tpd = Table(filas, colWidths=[W * .3, W * .35, W * .35])
    tpd.setStyle(TableStyle(estilo))
    el.append(tpd)

    # ---------- 8. glosario
    el.append(CondPageBreak(6 * cm))
    el += seccion(8, 'Palabras que usamos', None, '#4A6075')
    tg = Table([[P(f'<b>{L(a)}</b>', s_cellb), P(L(b), s_cell)] for a, b in d['glosario']], colWidths=[W * .3, W * .7])
    tg.setStyle(TableStyle([('ROWBACKGROUNDS', (0, 0), (-1, -1), [C('#F5F8FB'), C('#FFFFFF')]), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                            ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
    el.append(tg)
    el.append(Spacer(1, 10))
    el.append(P(L(d['aviso']), s_mut))

    pie_txt = _limpia(f"{d['laguna']} - {d['dia_txt']} - pronóstico descargado el {d['descargado']}")

    def pie(canv, doc_):
        canv.saveState()
        canv.setFillColor(C('#0FB5BA')); canv.rect(1.5 * cm, 1.05 * cm, W, 1.2, stroke=0, fill=1)
        canv.setFont('Helvetica', 7.5); canv.setFillColor(MUT)
        canv.drawString(1.5 * cm, 0.7 * cm, pie_txt)
        canv.drawRightString(1.5 * cm + W, 0.7 * cm, f'RAHU  ·  Página {doc_.page}')
        canv.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.6 * cm,
                            title=_limpia(f"Mi visita a {d['laguna']}"), author='RAHU')
    doc.build(el, onFirstPage=pie, onLaterPages=pie)
    return buf.getvalue()

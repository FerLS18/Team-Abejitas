"""Consejos del plan del día: implementos según el pronóstico, puntos a explorar y precauciones.
Las reglas por temperatura son un criterio orientativo del equipo, armado con listas de equipo de agencias de turismo y con las
medidas de protección UV del SENAMHI; no son una norma de ninguna institución."""
import numpy as np

FUENTES = {
    'uv': ('SENAMHI, medidas de protección contra la radiación UV', 'https://repositorio.senamhi.gob.pe/bitstream/handle/20.500.12542/897/Monitoreo-de-la-radiaci%C3%B3n-ultravioleta-2021.pdf'),
    'uv2': ('SENAMHI vía Andina, evitar el sol entre las 10:00 y las 16:00', 'https://andina.pe/ingles/noticia-radiacion-uv-alcanza-niveles-extremos-10-ciudades-de-sierra-y-selva-698766.aspx'),
    'nomades': ('Nomades, qué llevar a la Laguna 69 (polar, ropa térmica, impermeable)', 'https://www.nomades.com/huaraz/trekking-laguna-69-2-dias-id410?a=caminoviajera'),
    'explore': ('Explore-Share, equipo para Laguna 69 (agua, protector, gafas, gorra)', 'https://www.explore-share.com/es/trip/laguna-69-1-dia-guiado-trekking/'),
    'espectador': ('El Espectador, equipo recomendado (guantes, gafas UV, bloqueador)', 'https://www.elespectador.com/turismo/como-hacer-el-circuito-huayhuash-rutas-dias-dificultad-y-consejos-practicos/'),
    'comercio': ('El Comercio, objetos para la mochila (bloqueador, bálsamo labial, snacks)', 'https://elcomercio.pe/vamos/trekking-semana-santa-10-objetos-faltar-mochila-noticia-516186/'),
    'sernanp': ('SERNANP vía Andina, aclimatación y agencia autorizada', 'https://andina.pe/ingles/noticia-fiestas-patrias-conoce-los-atractivos-mas-populares-del-parque-huascaran-759661.aspx'),
    'bano': ('Inforegión / Expreso, prohibición de bañarse en las lagunas (SERNANP)', 'https://inforegion.pe/un-chapuzon-prohibido-turistas-ponen-en-jaque-el-ecosistema-y-su-propia-vida-en-las-lagunas-del-huascaran/'),
    'horario': ('SERNANP, horario de visitas del Parque Nacional Huascarán', 'https://visitaareasnaturales.sernanp.gob.pe/anps/parque-nacional-huascaran/'),
    'agencias': ('Tiempos y puntos de interés: agencias de turismo de Huaraz (ver lagunas.csv)', 'lagunas.csv'),
    'contactos': ('Huayhuash.com, contactos de emergencia en Huaraz (USAM-PNP, AGMP)', 'https://huayhuash.com/emergency_public_contacts.html'),
    'suero': ('WikEM, receta de suero oral casero (1 litro de agua, 6 cucharaditas rasas de azúcar y media de sal)', 'https://www.wikem.org/wiki/ORS/es'),
}


# ------------------------------------------------------------------ emergencias y primeros auxilios caseros
# Números verificados el 08/12/2026. 105, 106 y 116 son nacionales. USAM: rescate de alta montaña de la Policía (con base en Yungay,
# hoy también llamada DEPSAM). AGMP: Asociación de Guías de Montaña del Perú (Casa de Guías, Huaraz).
CONTACTOS = [
    dict(nombre='Rescate de alta montaña · Policía (USAM)', tel='043 393333', marcar='+5143393333', icono='escudo', principal=True,
         para='Accidente, persona herida o perdida en la montaña. Son los encargados de los rescates en la Cordillera Blanca.'),
    dict(nombre='Policía Nacional', tel='105', marcar='105', icono='alerta', para='Cualquier emergencia. Gratis desde cualquier celular.'),
    dict(nombre='SAMU · ambulancia', tel='106', marcar='106', icono='corazon', para='Una persona muy mal: no respira bien, se desmaya o está confundida.'),
    dict(nombre='Bomberos', tel='116', marcar='116', icono='alerta', para='Incendio, accidente en la carretera o rescate.'),
    dict(nombre='Casa de Guías de Huaraz (AGMP)', tel='043 421811', marcar='+5143421811', icono='bandera',
         para='Guías de montaña certificados que conocen las rutas y apoyan en rescates.'),
]

SI_ACCIDENTE = [
    'Mantén la calma y ponte a salvo tú primero: aléjate de la orilla, de las piedras sueltas y del pie del glaciar.',
    'No muevas a la persona herida si se golpeó la cabeza, el cuello o la espalda, salvo que corra más peligro donde está.',
    'Abrígala: ponle ropa encima y algo debajo (mochila, casaca) para que no toque el suelo frío.',
    'Llama y di despacio: qué pasó, en qué laguna o tramo de la ruta estás, cuántas personas son y cómo está el herido.',
    'Sin señal: sube a un punto más alto para buscar cobertura, o pide a otros caminantes que avisen en el puesto de control del parque o en el pueblo más cercano.',
    'Toca el silbato 3 veces seguidas, espera un minuto y repite: es la señal internacional de auxilio en la montaña.',
]

# Remedios caseros: qué hacer si te sientes mal o te olvidaste algo. Primeros auxilios básicos, no reemplazan a un médico.
REMEDIOS = [
    dict(titulo='Te duele la cabeza o te mareas (soroche leve)', icono='corazon',
         por='Para y descansa 15 a 30 minutos, toma agua a sorbos, come algo dulce y respira lento y profundo. Un mate de coca o de '
             'muña caliente ayuda a sentirte mejor. Si en media hora no mejoras, no sigas subiendo: baja.'),
    dict(titulo='Tienes frío y no trajiste abrigo', icono='capas',
         por='Ponte todo lo que tengas, en capas. Una bolsa de plástico grande, con agujeros para la cabeza y los brazos, debajo de la '
             'casaca corta el viento. Pon las manos bajo las axilas, cámbiate las medias si están mojadas, come algo y empieza a bajar caminando.'),
    dict(titulo='Olvidaste el bloqueador o los lentes de sol', icono='crema',
         por='Tápate la piel con ropa, gorra o un pañuelo, y busca sombra en las paradas: a esta altura el sol quema en minutos aunque '
             'esté nublado. Si ya te quemaste, ponte paños con agua fría (nunca hielo) y toma bastante agua.'),
    dict(titulo='Te quedaste sin agua o te sientes débil', icono='botella',
         por='Prepara suero casero: 1 litro de agua, 6 cucharaditas rasas de azúcar y media cucharadita de sal (no más sal); tómalo a sorbos. '
             'No tomes agua de la laguna o del río sin hervirla o tratarla.', fuente='suero'),
    dict(titulo='Te salió una ampolla en el pie', icono='bota',
         por='No la revientes. Cúbrela con esparadrapo, cinta o una curita antes de que se rompa, y ponte medias secas. '
             'Si se rompió, lávala con agua limpia y tápala.'),
    dict(titulo='Te torciste el tobillo', icono='pie',
         por='No sigas subiendo. Ajusta el pie con una venda o un pañuelo (firme, sin cortar la circulación), apóyate en un palo o '
             'bastón y baja despacio, acompañado. Si el pie se hincha mucho o no puedes apoyarlo, pide ayuda.'),
    dict(titulo='Te agarra una tormenta, granizo o rayos', icono='alerta',
         por='Baja de las crestas y de los lugares altos, aléjate de la orilla y de los árboles solos. Agáchate sobre tu mochila, '
             'con los pies juntos, lejos de bastones y objetos de metal, y espera a que pase.'),
    dict(titulo='Te separaste de tu grupo', icono='brujula',
         por='Quédate en el sendero, no tomes atajos y no camines de noche. Toca el silbato 3 veces y espera: es más fácil que te '
             'encuentren si no te mueves.'),
]

SENALES_GRAVES = ('Baja de inmediato y llama al 043 393333 o al 106 si alguien tiene: confusión o habla raro, no puede caminar en línea '
                  'recta, le falta el aire aun descansando, tos con flema rosada, labios o uñas azuladas, o un dolor de cabeza muy fuerte '
                  'que no se calma.')
AVISO_REMEDIOS = 'Son primeros auxilios básicos: ayudan mientras bajas o llega la ayuda, pero no reemplazan la atención de un médico.'


def mochila(tmin, vmax_dia, hr_max, vmax_umbral, tmax=None, subida_h=None):
    """Lo que conviene llevar, con un porqué corto en palabras sencillas.
    Devuelve [(grupo, icono_grupo, [dict(titulo, por, icono, fuente), ...]), ...]."""
    tmax = tmin if tmax is None else tmax
    km = vmax_dia * 3.6
    abrigo = []
    if tmin < 1:
        abrigo += [dict(titulo='Ropa térmica (primera capa)', por=f'Arriba bajará hasta {tmin:.0f} °C: es lo que te guarda el calor.', icono='capas', fuente='nomades'),
                   dict(titulo='Polar o vellón', por='Abriga sin pesar; póntelo en las paradas.', icono='polar', fuente='nomades'),
                   dict(titulo='Guantes y gorro', por='Con frío bajo cero, manos y orejas se enfrían primero.', icono='guantes', fuente='espectador')]
    elif tmin < 6:
        abrigo += [dict(titulo='Polar o vellón', por=f'Entre {tmin:.0f} y {tmax:.0f} °C en la laguna: abrígate al parar.', icono='polar', fuente='nomades'),
                   dict(titulo='Ropa en capas (manga larga y corta)', por='Subiendo darás calor; arriba, frío. Con capas te ajustas.', icono='capas', fuente='nomades')]
    else:
        abrigo += [dict(titulo='Capas ligeras y un polar', por=f'Hasta {tmax:.0f} °C: no hará mucho frío, pero sí en las paradas.', icono='capas', fuente='nomades')]
    if vmax_dia >= 0.6 * vmax_umbral:
        abrigo += [dict(titulo='Cortaviento', por=f'Viento de hasta {km:.0f} km/h: el viento hace sentir más frío.', icono='viento', fuente='nomades')]
    if hr_max >= 80:
        abrigo += [dict(titulo='Chaqueta y pantalón impermeables', por=f'Humedad de hasta {hr_max:.0f} %: puede llover o nevar de un momento a otro.', icono='chaqueta', fuente='nomades')]
    sol = [dict(titulo='Lentes de sol con filtro UV y sombrero', por='Sobre 4 000 m el sol es mucho más fuerte, aunque esté nublado.', icono='gafas', fuente='uv'),
           dict(titulo='Protector solar 50+ y bálsamo labial', por='Ponte antes de salir y vuelve a ponerte cada 2 horas.', icono='crema', fuente='uv'),
           dict(titulo='Cuida las horas de más sol', por='Entre las 10:00 y las 16:00 la radiación es más fuerte: busca sombra al descansar.', icono='sol', fuente='uv2', consejo=True)]
    camino = [dict(titulo='Zapatos de trekking', por='El sendero tiene piedras sueltas y tramos con barro.', icono='bota', fuente='nomades'),
              dict(titulo='Agua (unos 2 litros)', por='En altura te deshidratas más rápido, aunque no tengas sed.', icono='botella', fuente='explore'),
              dict(titulo='Algo de comer', por=((f'Son unas {subida_h:g} horas de subida' if subida_h > 1 else 'Es cerca de 1 hora de subida') + ': come algo en cada parada.' if subida_h else 'Fruta, frutos secos o un sándwich para recargar.'),
                   icono='cubiertos', fuente='explore')]
    return [('Abrigo', 'termo', abrigo), ('Sol', 'sol', sol), ('Camino', 'bota', camino)]


def implementos(tmin, vmax_dia, hr_max, vmax_umbral):
    """Devuelve [(grupo, [(texto, fuente), ...]), ...] según el pronóstico en la laguna ese día (versión corta de `mochila`)."""
    return [(g, [(it['titulo'], it['fuente']) for it in items]) for g, _, items in mochila(tmin, vmax_dia, hr_max, vmax_umbral)]


def precauciones(r, p, tmax, vmax, plan_dias, ref_fecha_txt):
    """Precauciones fijas (con fuente) y las que salen del pronóstico de esta laguna y día."""
    fijas = [
        ('No te bañes ni entres a la laguna: es una infracción sancionable y hay riesgo de hipotermia.', 'bano'),
        ('Aclimátate un día antes: pasa al menos una noche en Huaraz antes de subir al parque.', 'sernanp'),
        ('Ve con guía si no conoces la ruta: SERNANP recomienda agencias o guías autorizados.', 'sernanp'),
        ('Entra temprano al parque: el ingreso cierra a media tarde (hacia las 15:00; confírmalo con SERNANP).', 'horario'),
    ]
    dinamicas = []
    if p and p.get('tipo') == 'riesgo':
        dinamicas.append('Ese día ninguna salida es segura: si aun así vas, la hora mostrada es la menos expuesta, no una recomendación.')
    elif p and p.get('tipo') == 'dudosa':
        dinamicas.append('En la laguna las condiciones están cerca del límite: lleva margen de tiempo y vuelve antes.')
    if r.get('conf_baja'):
        dinamicas.append('Nuestros modelos no se ponen de acuerdo para ese día: vuelve a revisar el pronóstico la noche anterior.')
    if r.get('distinto'):
        dinamicas.append('Otros pronósticos gratuitos dicen algo distinto para ese día: no te confíes y revisa el cielo antes de subir.')
    if p and p.get('V') is not None and p['V'] >= 0.8 * vmax:
        dinamicas.append(f"El viento en la laguna estará cerca del límite ({p['V'] * 3.6:.0f} km/h): abrígate y aléjate de los bordes.")
    return fijas, dinamicas


def advertencias_futuras(plan_dias, idx_dia, ref, dia_relativo):
    """Líneas sobre los días siguientes al elegido: los que no tienen salida apta."""
    import pandas as pd
    out = []
    for k, q in enumerate(plan_dias):
        if k <= idx_dia:
            continue
        cuando = dia_relativo(pd.Timestamp(q['dia']), ref)
        if q['tipo'] in (None, 'riesgo'):
            out.append(f"{cuando.capitalize()}: sin salida apta con los umbrales actuales.")
        elif q['tipo'] == 'dudosa':
            out.append(f"{cuando.capitalize()}: solo una salida dudosa ({q['salir']:02d}:00).")
    return out

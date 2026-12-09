"""Perfil opcional del visitante: ajusta el viento máximo apto y agrega consejos. Reglas fijas y conservadoras (no es consejo médico).
Privacidad: edad, experiencia y actividad pueden guardarse bajo un código de viajero. Las condiciones de salud NO se guardan: solo viven en esta sesión."""
import random

SIN = 'Sin indicar'
EDADES = [SIN, 'Menor de 12', '12 a 17', '18 a 59', '60 o más']
EXPER = [SIN, 'Primera vez en altura', 'Ya estuve sobre 4 000 m']
ACTIV = [SIN, 'Caminata', 'Fotografía', 'Camping', 'Viaje con niños']
ACOMP = [SIN, 'Voy solo o sola', 'En pareja o con amigos', 'Con niños', 'En grupo con guía']
CONDS = ['Problemas del corazón o presión alta', 'Problemas respiratorios (asma, EPOC)', 'Embarazo',
         'Mareo o mal de altura en viajes anteriores', 'Otra condición que me preocupa']


def desde_estado(ss):
    return dict(edad=ss.get('w_pf_edad', SIN), exp=ss.get('w_pf_exp', SIN), act=ss.get('w_pf_act', SIN), conds=list(ss.get('w_pf_conds') or []),
                acomp=ss.get('w_pf_acomp', SIN), nombre=(ss.get('w_pf_nombre') or '').strip())


def activo(pf):
    return pf['edad'] != SIN or pf['exp'] != SIN or pf['act'] != SIN or pf.get('acomp', SIN) != SIN or bool(pf['conds'])


def ajustes(pf):
    """Devuelve dvmax (≤ 0, m/s) y listas de consejos extra: llevar, precauciones, explorar."""
    llevar, prec, expl = [], [], []
    dv = 0.0
    if pf['edad'] in ('Menor de 12', '60 o más') or pf['act'] == 'Viaje con niños' or pf.get('acomp') == 'Con niños':
        dv = -2.0
        llevar.append('Abrigo extra y algo de comer: se enfrían y se cansan antes.')
        prec.append('Da más margen: ritmo lento, pausas cada 45 minutos y vuelve 1 hora antes de lo planeado.')
    if pf['edad'] == '12 a 17':
        prec.append('Los menores de edad deben ir siempre acompañados por un adulto.')
    if pf['exp'] == 'Primera vez en altura':
        prec.append('Es tu primera vez en altura: pasa al menos 1 o 2 noches en Huaraz antes y sube despacio. Si hay dolor de cabeza fuerte, náuseas o mareo, baja.')
    if pf['act'] == 'Camping':
        llevar.append('Saco de dormir para bajo cero y una carpa que aguante el viento.')
        prec.append('La noche será más fría que el mínimo previsto del día. Confirma con SERNANP si se puede acampar en esa zona.')
    if pf['act'] == 'Fotografía':
        llevar.append('Baterías de repuesto en un bolsillo interior: el frío las descarga.')
    if pf['act'] == 'Caminata':
        llevar.append('Botas con buen agarre y bastones para la bajada.')
    if pf.get('acomp') == 'Voy solo o sola':
        prec.append('Vas sin compañía: avisa a alguien en Huaraz tu ruta y tu hora de regreso antes de salir.')
    if pf.get('acomp') == 'En grupo con guía':
        prec.append('Vas con guía: comparte este plan con tu guía y sigue sus indicaciones si el clima cambia.')
    if pf['conds']:
        if any(c.startswith(('Problemas del corazón', 'Problemas respiratorios', 'Embarazo')) for c in pf['conds']):
            dv = -2.0
        prec.append('Por la condición que indicaste, consulta a tu médico antes de subir sobre 4 000 m, no vayas solo y lleva tu medicación. Esta app es una guía, no consejo médico.')
        prec.append('Si sientes falta de aire, dolor en el pecho o confusión, baja de inmediato.')
    return dict(dvmax=dv, llevar=llevar, prec=prec, expl=expl)


def etiqueta(pf):
    """Texto corto de para quién es el plan (sin mencionar la salud)."""
    partes = [x for x in (pf['edad'], pf['exp'], pf['act'], pf.get('acomp', SIN)) if x != SIN]
    if pf['conds']:
        partes.append('con precauciones adicionales')
    return ' · '.join(partes)


def nuevo_codigo():
    return 'ABEJA-' + ''.join(random.choice('23456789ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(5))


def motivo_ajuste(pf, dv, vmax):
    """Frase que explica por qué el plan es más estricto para esta persona (sin nombrar la condición de salud)."""
    if dv >= 0:
        return None
    if pf.get('acomp') == 'Con niños' or pf['act'] == 'Viaje con niños' or pf['edad'] == 'Menor de 12':
        quien = 'vas con niños'
    elif pf['edad'] == '60 o más':
        quien = 'nos contaste tu edad'
    else:
        quien = 'nos contaste que debes cuidarte'
    return f'Como {quien}, usamos para ti un límite de viento más bajo ({vmax * 3.6:.0f} km/h en lugar de {(vmax - dv) * 3.6:.0f} km/h).'

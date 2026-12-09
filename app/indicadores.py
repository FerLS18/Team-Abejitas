"""Indicadores para el producto RAHU.

Entrada: predicciones del modelo con forma (H, 70, 35, 4) en el orden [RH %, T K, U m/s, V m/s]
(H horas consecutivas) y el DEM (70, 35) en metros. Fila 0 = sur (igual que WRF y DEM).
"""
import numpy as np

IDX_RH, IDX_T, IDX_U, IDX_V = 0, 1, 2, 3
UMBRAL_GLACIAR_M = 4800  # configurable: altura desde la cual se considera zona glaciar


def temp_c(P):
    return P[..., IDX_T] - 273.15  # (H,70,35)


def viento(P):
    return np.hypot(P[..., IDX_U], P[..., IDX_V])  # m/s


def mascara_glaciar(dem, umbral=UMBRAL_GLACIAR_M):
    return dem >= umbral


def horas_sobre_cero(P, dem, umbral=UMBRAL_GLACIAR_M):
    """Horas con T > 0 °C en cada celda de la zona glaciar. Devuelve (70,35); NaN fuera de la zona."""
    T = temp_c(P)
    horas = (T > 0).sum(axis=0).astype(float)
    return np.where(mascara_glaciar(dem, umbral), horas, np.nan)


def isoterma_cero(P, dem, r2_min=0.6):
    """Altura (m) de la isoterma de 0 °C por hora, con regresión T vs altitud.
    Devuelve (alturas[H], r2[H]); NaN si el ajuste es malo o la pendiente no es negativa."""
    T = temp_c(P)
    z = dem.ravel()
    alturas, r2s = [], []
    for h in range(T.shape[0]):
        t = T[h].ravel()
        a, b = np.polyfit(z, t, 1)  # t = a*z + b
        pred = a * z + b
        ss_res = np.sum((t - pred) ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        r2s.append(r2)
        alturas.append(-b / a if (a < 0 and r2 >= r2_min) else np.nan)
    return np.array(alturas), np.array(r2s)


def amplitud_termica(P, dem=None, umbral=None):
    """Máxima menos mínima temperatura en el periodo, por celda (°C)."""
    T = temp_c(P)
    amp = T.max(axis=0) - T.min(axis=0)
    if dem is not None and umbral is not None:
        amp = np.where(dem >= umbral, amp, np.nan)
    return amp


def sensacion_termica(P):
    """Sensación térmica (°C), fórmula de viento-frío; válida con T<=10 °C y viento>4.8 km/h.
    Fuera de ese rango devuelve la temperatura del aire."""
    T = temp_c(P)
    v = viento(P) * 3.6  # km/h
    wc = 13.12 + 0.6215 * T - 11.37 * v**0.16 + 0.3965 * T * v**0.16
    return np.where((T <= 10) & (v > 4.8), wc, T)


def ventanas_seguras(P, viento_max=8.0, temp_max_c=0.0, dem=None, umbral=UMBRAL_GLACIAR_M):
    """Horas (bool, H) en que el viento medio de la zona glaciar < viento_max (m/s) y T media < temp_max_c."""
    m = mascara_glaciar(dem, umbral) if dem is not None else np.ones(P.shape[1:3], bool)
    if not m.any():
        m = np.ones_like(m)
    T = temp_c(P)[:, m].mean(axis=1)
    v = viento(P)[:, m].mean(axis=1)
    return (v < viento_max) & (T < temp_max_c)


def nivel_alerta(horas_sobre0, total_horas):
    """Nivel 0-3 según la fracción de horas sobre 0 °C. Umbrales de EJEMPLO: deben validarse con INAIGEM."""
    f = horas_sobre0 / max(total_horas, 1)
    return int(np.digitize(f, [0.10, 0.35, 0.65]))


NIVELES = ["Normal", "Atención", "Alerta", "Alerta alta"]
# RAHU · tu guía de lagunas glaciares de la Cordillera Blanca

> **RAHU** quiere decir **nevado** o **glaciar** en el quechua de Áncash. Así se llama en Huaraz a las montañas de hielo
> que alimentan las lagunas turquesa de la Cordillera Blanca.

**¿Puedo ir mañana a la Laguna 513 o a Parón, y a qué hora salgo?**
RAHU es una app web para **turistas que visitan las lagunas glaciares de la Cordillera Blanca** (Áncash, Perú). Le responde en
lenguaje simple si conviene ir, qué día, a qué hora salir de Huaraz, qué llevar y por qué. El pronóstico usa el
**mismo modelo de IA con el que hicimos nuestro envío a Kaggle**: toma el GFS de 27 km de Open-Meteo y lo baja a mapas de 3 km.

> Es una herramienta de apoyo a la planificación. **No reemplaza las alertas oficiales** de SENAMHI, INDECI, INAIGEM ni
> SERNANP. Los límites de temperatura y viento son criterios del equipo, no normas oficiales.

| | |
|---|---|
| 🎥 **Video pitch (≤ 5 min)** | `PEGAR_ENLACE_DEL_VIDEO` |
| 🌐 **Producto en línea** | `PEGAR_ENLACE_DE_LA_APP` (o ejecútalo en tu computadora, ver abajo) |
| 🏆 **Competencia Kaggle** | `PEGAR_ENLACE_DE_KAGGLE` |
| 📓 **Notebook del modelo** | [`NOMBRE_DEL_NOTEBOOK.ipynb`](NOMBRE_DEL_NOTEBOOK.ipynb) |

## Equipo
| Integrante | Rol |
|---|---|
| `NOMBRE 1` | Modelo y envío a Kaggle |
| `NOMBRE 2` | Producto (app) y experiencia de usuario |
| `NOMBRE 3` | … |

---

## ¿Para quién es y qué problema resuelve?
Un turista que llega a Huaraz no sabe que en una laguna a 4 500 m el tiempo cambia de hora en hora. La app del clima del
celular usa celdas de unos 27 km, que mezclan el valle con los nevados. Muchas excursiones terminan con lluvia, viento
fuerte o frío peligroso en plena subida, o con la laguna tapada por nubes.

RAHU le dice a esa persona, en su idioma y sin términos técnicos:
- **Si conviene ir**: *Buen momento*, *Con cuidado* o *Mejor otro día*, para cada laguna y cada día de los próximos 3.
- **A qué hora salir de Huaraz** para estar en la laguna en la mejor ventana, teniendo en cuenta los tiempos de subida
  y bajada y el cierre del ingreso al parque.
- **Por qué**: cuatro factores (deshielo, lluvia y nubes, viento y frío), cada uno explicado con su hora.
- **Qué llevar y qué precauciones tomar**, ajustado al pronóstico y a su perfil: experiencia, aclimatación y si viaja con niños.

## Qué puede hacer el usuario
| Sección | Para qué sirve |
|---|---|
| **Mi plan** | Veredicto del día, línea de tiempo de la visita, mochila con checklist, precauciones, **qué hacer si te sientes mal o te olvidaste algo**, **teléfonos de emergencia** (rescate de alta montaña, 105, 106, 116) y **guía PDF a color para llevar sin señal**. |
| **¿Qué día voy?** | Compara las 4 lagunas en los próximos días y recomienda el mejor día y la mejor hora. |
| **Mi diario** | *Pasaporte de lagunas*: sellos de lagunas visitadas, logros, cuenta regresiva de próximos viajes y **postales descargables** para compartir. |
| **Cómo funciona** | Muestra, con el pronóstico real, en qué cambia la decisión entre la app del clima común (27 km) y nuestro modelo (3 km). |
| **Yaku** (asistente) | Responde preguntas como "¿qué llevo?" o "¿y si salgo a las 7?" usando solo los datos que la app ya calculó. |

Lagunas incluidas: **Laguna 513, Palcacocha, Parón y Safuna Alta** ([lagunas.csv](lagunas.csv), con fuentes de coordenadas y tiempos de ruta).

## Cómo usa el modelo (de principio a fin)
```
Open-Meteo (GFS 27 km, en vivo) ──► modelo.py (mismo ensemble del envío a Kaggle) ──► mapas de 3 km por hora
      │ si falla: último pronóstico guardado                                                  (temperatura, humedad, viento…)
      │ y si no hay: datos de demostración                                                    │
      ▼                                                                                       ▼
decision.py: celda de 3 km de cada laguna → 4 factores por hora → Apto / Con cuidado / No apto → mejor hora de salida
      ▼
traductor.py + consejos.py: frases simples, mochila y precauciones  ──►  app.py (Streamlit), PDF y diario
```
- **Pesos:** `models/modelo_ensemble.pt` trae las **5 redes Net4** del envío final (0.49003 en Kaggle) y `models/modelo_aux.npz`
  trae las rejillas GFS y WRF, el relieve, la normalización, la climatología y la configuración (lags y mezcla). La app reconoce
  cada red por sus pesos; si se agregan U-Net (`unet_*.pt`), las mezcla con las Net4 en la proporción indicada en la configuración.
- **Confianza:** si las redes del ensemble no coinciden entre sí, la app baja la confianza y lo avisa.
- **Respaldo sin internet:** si Open-Meteo no responde, la app usa la última descarga guardada
  (`models/ultimo_gfs.npz`). Si tampoco hay, pasa a datos de demostración (`models/demo_gfs.npz`) y lo avisa claramente.

## Cómo ejecutarlo en tu computadora
Requisitos: **Python 3.10 o superior** e internet para el pronóstico en vivo. Sin internet, funciona con datos de demostración.

```bash
# 1. Clonar el repositorio y entrar a la carpeta del producto
git clone PEGAR_URL_DEL_REPO
cd NOMBRE_DEL_REPO

# 2. Crear y activar un entorno virtual
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac / Linux

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar
streamlit run app/app.py
```
Se abre en el navegador, normalmente en http://localhost:8501.

**Si `models/` aparece con carpetas en vez de archivos** (pasa con algunas descargas en ZIP), ejecuta `python reparar_models.py` desde la raíz del repositorio
una vez para reconstruir `modelo_ensemble.pt`, `modelo_aux.npz` y `demo_gfs.npz`.

### Opcional (la app funciona sin esto)
Crea `.streamlit/secrets.toml`. Ese archivo **no se sube al repositorio**.
```toml
supabase_url = "https://TU-PROYECTO.supabase.co"   # guardar perfiles, viajes y diario en la nube
supabase_key = "TU_CLAVE_ANON"
anthropic_api_key = "TU_CLAVE"                     # Yaku redacta con IA (requiere: pip install anthropic)
```
- **Sin Supabase:** los datos se guardan en archivos CSV locales. Para usar Supabase, ejecuta antes
  [supabase_schema.sql](supabase_schema.sql) en el editor SQL de tu proyecto.
- **Sin clave de IA:** Yaku responde con reglas en Python, sin costo.
- **Privacidad:** las condiciones de salud nunca se envían a la IA ni se guardan.

## Archivos principales
| Archivo | Qué hace |
|---|---|
| [app.py](app.py) | Interfaz (Streamlit): secciones, registro con código de viajero, PDF y diario |
| [modelo.py](modelo.py) | Carga los pesos del envío y predice los mapas de 3 km |
| [openmeteo.py](openmeteo.py) | Descarga el GFS actual de Open-Meteo |
| [decision.py](decision.py) | Lógica de decisión: 4 factores, horas aptas, mejor salida y confianza |
| [traductor.py](traductor.py) · [consejos.py](consejos.py) · [perfil.py](perfil.py) | Lenguaje simple, mochila y precauciones según el perfil |
| [asistente.py](asistente.py) | Yaku, el asistente |
| [pdf_plan.py](pdf_plan.py) · [diario.py](diario.py) | Guía PDF a color, pasaporte, logros y postales |
| [indicadores.py](indicadores.py) · [ilustracion.py](ilustracion.py) | Cálculos auxiliares e ilustraciones |
| [style.css](style.css) | Diseño visual |
| [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) | Reporte del producto |

## Limitaciones
- Cubre 4 lagunas y 3 días (lo que permite el horizonte del pronóstico).
- No predice aluviones, avalanchas ni caudales. Los límites de temperatura y viento son criterios del equipo, por validar con guías locales.
- Los tiempos de ruta vienen de agencias de turismo de Huaraz y son aproximados.

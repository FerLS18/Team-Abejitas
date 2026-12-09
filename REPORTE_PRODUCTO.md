<<<<<<< HEAD
# Reporte del producto · RAHU

**RAHU** (en quechua de Áncash, *nevado* o *glaciar*) es una guía inteligente para turistas que visitan las lagunas
glaciares de la Cordillera Blanca. Con el modelo de IA del equipo, que baja el pronóstico de 27 km a 3 km, le dice a
cada visitante si conviene ir, qué día, a qué hora salir, qué llevar y por qué.

> Si la plantilla oficial del hackathon trae otras secciones, copia este contenido en ellas. Los textos `PEGAR_…`
> los completa el equipo.

## 1. Datos del equipo
- **Equipo:** Abejitas
- **Integrantes:** `NOMBRE 1`, `NOMBRE 2`, `NOMBRE 3`
- **Repositorio:** `PEGAR_URL_DEL_REPO` · **Producto:** `PEGAR_ENLACE_DE_LA_APP` · **Video:** `PEGAR_ENLACE_DEL_VIDEO`
- **Score Kaggle (público / privado):** 0.49003 / `___` (el privado se ve al cierre)

## 2. Problema
Cada año miles de turistas suben a las lagunas glaciares de la Cordillera Blanca: Laguna 513, Parón, Palcacocha y
Safuna Alta, entre 4 100 y 4 600 m. Planifican con la app del clima del celular, que usa modelos globales de unos
**27 km**. Una celda así mezcla el valle de Huaraz (3 050 m) con los nevados (más de 6 000 m), así que la temperatura,
el viento y la humedad que muestra no son los de la laguna.

El resultado son excursiones en la peor hora: lluvia o nieve en la subida, viento fuerte en la orilla, frío bajo cero
al bajar o una laguna tapada por nubes. Además, el turista no sabe interpretar un pronóstico de montaña ni sabe qué llevar.

## 3. Usuario
**Turista nacional o extranjero, sin experiencia de montaña**, que está en Huaraz o planea su viaje y decide **qué
día y a qué hora** visitar una laguna. Lo usa desde el celular, muchas veces con poca señal.
Usuarios secundarios: guías y agencias pequeñas que arman la salida del grupo.

## 4. Solución
**RAHU**, una app web (Streamlit) que responde en lenguaje simple:
1. **¿Voy o no?** Veredicto por laguna y día: *Buen momento*, *Con cuidado* o *Mejor otro día*.
2. **¿A qué hora salgo de Huaraz?** Mejor ventana con al menos 3 h seguidas aptas. Considera los tiempos de subida
   y bajada de cada ruta, el tiempo en la laguna y el cierre del ingreso al parque (≈15:00).
3. **¿Por qué?** Cuatro factores con su hora: **deshielo** (temperatura sobre el límite), **lluvia y nubes**
   (humedad ≥ 88 % y ≥ 95 %), **viento** y **frío**.
4. **¿Qué llevo y qué cuidado tengo?** Mochila y precauciones calculadas con el pronóstico y el perfil (experiencia,
   aclimatación, si viaja con niños). Las condiciones de salud se usan solo en el navegador: no se guardan ni se envían a la IA.
5. **Para llevar sin señal:** guía PDF a color con horario, mochila marcable, señales de alerta y teléfonos de emergencia.
6. **Para volver:** *Pasaporte de lagunas* con sellos, logros y postales descargables, y la pregunta "¿Acertamos?",
   que recoge lo que el turista vio para validar el pronóstico.

Otras partes: **Yaku**, un asistente que responde solo con los datos ya calculados (sin inventar), y un **código de viajero**
que guarda el perfil y los viajes sin pedir correo ni contraseña.

## 5. Uso del modelo (núcleo del producto)
- **Modelo:** el **mismo ensemble** del envío final a Kaggle. Toma el GFS de 27 km (3 horas de contexto: t-2, t-1, t)
  y genera mapas tipo WRF de **3 km** con 4 variables. `PEGAR_DESCRIPCION_BREVE_DEL_MODELO_FINAL` (arquitectura,
  número de redes, entradas).
- **Pesos:** `models/modelo_ensemble.pt` y `models/modelo_aux.npz`, cargados por `modelo.py`.
- **Entrada en vivo:** GFS de **Open-Meteo**, descargado al abrir la app y guardado una hora en caché. Si falla, se usa la
  última descarga guardada; si no hay ninguna, datos de demostración con un aviso visible.
- **De la predicción a la decisión:** para cada laguna se toma su celda de 3 km. Hora por hora se evalúan los 4 factores,
  y la **dispersión entre las redes del ensemble** sirve como confianza: si las redes no coinciden, la hora pasa a *Con
  cuidado*. Con eso se calculan las horas aptas, la mejor ventana y la hora de salida.
- **Sin el modelo no hay producto:** el veredicto, la hora de salida, la mochila, el PDF y las respuestas de Yaku salen
  de la predicción de 3 km.

## 6. Valor del modelo frente al GFS
La sección *Cómo funciona* compara, con el pronóstico del día, la decisión que tomaría alguien con el GFS de 27 km
interpolado y la que da el modelo de 3 km.

| Métrica (datos de validación del reto) | Valor |
|---|---|
| Error del GFS interpolado vs. WRF (`PEGAR_MÉTRICA`, p. ej. RMSE de temperatura) | `___` |
| Error del modelo vs. WRF | `___` |
| % de horas en que GFS y modelo dan una **decisión distinta** (apto / no apto) | `___ %` (ver `validacion.json`) |

## 7. Recorrido de uso
1. El turista abre la app, cuenta en 3 pasos su experiencia y con quién viaja, y recibe un código de viajero.
2. En **Mi plan** ve: "Laguna 513, jueves: Buen momento. Sal de Huaraz a las 5:00; el viento sube después de las 13:00."
3. Revisa **¿Por qué?**, marca su mochila y descarga la **guía PDF**.
4. Después del paseo sella su **pasaporte**, descarga la postal y responde **¿Acertamos?**

## 8. Limitaciones y riesgos
- No predice aluviones, avalanchas, desprendimientos ni caudales. **No reemplaza** a SENAMHI, INDECI, INAIGEM ni SERNANP,
  y la app lo dice en cada pantalla.
- Los límites de temperatura y viento son criterios del equipo, por validar con guías y rescatistas locales.
- El horizonte es de ~3 días, el que da el GFS usado en el reto; la confianza baja con los días.
- El modelo se entrenó con un dominio y un periodo concretos del reto: fuera de ese dominio no aplica.
- **Privacidad:** el registro no pide correo, las claves no están en el código y los datos de salud no se guardan.

## 9. Próximos pasos
- Validar los límites con la Casa de Guías de Huaraz y con los avisos de "¿Acertamos?".
- Agregar más lagunas y rutas (Llanganuco, Churup, Santa Cruz).
- Versión en inglés para turistas extranjeros.
- Alertas por WhatsApp el día anterior a la salida.

## 10. Reproducibilidad
- **Notebook de entrenamiento:** `NOMBRE_DEL_NOTEBOOK.ipynb`. Entrena el modelo y genera `submission.csv`.
- **Pesos:** carpeta `models/` (o `PEGAR_ENLACE_DRIVE` si pesan más de 100 MB).
- **Producto:** `pip install -r requirements.txt` y luego `streamlit run app.py`. Detalles en el [README](README.md).
=======
# Reporte del producto · [Nombre del equipo]

> **Plantilla.** Copia este archivo a la raíz del repositorio de tu equipo y responde cada sección. Sé breve y concreto: 1 a 2 párrafos por pregunta, con números donde puedas. El jurado lo lee durante la preselección.

**Integrantes:** [Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4]
**Producto:** [link al aplicativo o "se ejecuta en local, ver README"]
**Video pitch:** [link]

---

## 1. ¿Qué modelo o arquitectura usaron?

Describe tu modelo de downscaling: arquitectura (por ejemplo, CNN, U-Net, ConvLSTM, transformer), qué entradas usa (horas del GFS, relieve, variables extra creadas a partir de la data oficial), la función de pérdida y cómo validaste (qué corte temporal).

| | |
|---|---|
| Arquitectura | |
| Parámetros / tamaño de los pesos | |
| Score en el leaderboard público | |
| Score en tu validación local | |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | |

## 2. ¿Para quién es y qué problema le resuelve?

¿Quién es tu usuario concreto (agricultor, guía de montaña, municipalidad…)? ¿Qué decisión/accion/etc toma hoy sin buena información y qué decide/toma/etc distinto con tu producto?

## 3. ¿Cuál es la propuesta de valor del producto?

En una o dos frases: qué gana el usuario al usar tu producto. Si puedes, cuantifícalo (tiempo, dinero, riesgo evitado, alcance).

## 4. ¿Por qué tu producto es diferente a algo usual?

¿Qué lo distingue de una app de clima común o de un mapa con el pronóstico? ¿Qué hace que el usuario lo prefiera?

## 5. ¿Cómo usa el producto la salida de tu modelo?

Explica el flujo de punta a punta: de dónde sale el GFS, cómo pasa por tu modelo y qué hace el producto con los mapas de 3 km. Si agregaste otras herramientas alrededor (LLM, traducción, alertas, otras fuentes de datos), di qué aporta cada una.

## 6. Limitaciones y próximos pasos

¿Dónde falla o es menos confiable tu modelo o tu producto (zonas, variables, horas)? ¿Que podrías agregarle al producto? ¿Qué harían con más tiempo?
>>>>>>> 9c53f007dd56b2fc1eb9ff59ce80cf370563ef9f

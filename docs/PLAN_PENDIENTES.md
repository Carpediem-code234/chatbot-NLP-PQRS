# Plan de pendientes

Borrador del 2026-12-03 para revisar y modificar (revisado el mismo día, tarde: punto 8 hecho, reentrenamiento de BETO agregado y punto 13 nuevo). En cada punto, marca la **Decisión** (`hacer`, `cambiar`, `aplazar` o `descartar`) y escribe tus cambios debajo. Nada de esto está aprobado todavía.

## Parte A · Qué se genera solo y dónde se explica

| Qué | Cómo se genera | ¿En git? | Dónde se explica |
|---|---|---|---|
| Dataset sintético `data/raw/pqrs_salud_sintetico.csv` | `python -m src.generar_dataset` (3.165 filas) y `python -m src.generar_dataset_v2` (sobrescribe el CSV con las 10.728 filas) | Sí | README, «Instalación y uso»; `data/README.md` y el inicio de cada programa. Falta una prueba automática de `generar_dataset_v2` |
| Glosario ampliado `data/raw/glosario_way_esp_ampliado.csv` | `python -m src.glosario_wayuu` (necesita el corpus en `data/external/`) | Sí | Inicio de `src/glosario_wayuu.py` |
| Bitácora de hiperparámetros `results/experimentos.csv` | `python -m src.ajustar` | Sí | README, «Resultados» |
| Modelo M3 `models/modelo_pqrs_m3.joblib`, métricas y figuras de `results/` | `python -m src.entrenar` (`--rapido` omite las 10 particiones). El bot lo reentrena solo tras cada `#nuevo` | Modelo no; `results/` sí | Inicio de `src/entrenar.py`; README, «Instalación y uso» |
| Comparación de BETO `results/beto/` | `notebooks/04_beto_colab.ipynb` (Colab, GPU) | Sí | El notebook y README, «Instalación y uso» |
| Datos para reentrenar BETO `data/beto/datos_beto.zip` | `python -m src.preparar_beto` (`--estado` dice si BETO está al día) | No | `docs/REENTRENAR_BETO.md` |
| Pesos de BETO `models/beto/` | `notebooks/05_beto_ct2_colab.ipynb` → `beto_ct2.zip` (con `DATOS_LOCALES = True` usa los datos del bot y recalibra temperatura y τ) | No | `docs/REENTRENAR_BETO.md`, el notebook y el inicio de `src/beto_ct2.py` |
| `models/beto/modelo_beto.joblib` y `results/beto/medicion_local.json` | `python -m src.evaluar_beto` | Modelo no; medición sí | Inicio de `src/evaluar_beto.py` |
| Traductor `models/traductor_wayuu/` | `notebooks/03_traductor_wayuu_colab.ipynb` y `python -m src.reparar_traductor` | No | `docs/DESPLIEGUE_WHATSAPP.md`, sección 0 |
| EDA del corpus completo `notebooks/06_EDA_corpus_completo.ipynb` | A mano (solo lee `data/raw/`) | Aún no: lo creó otra sesión, junto con un cambio en el README sin confirmar | El README, «Estructura» |
| Mediciones `results/conversaciones/` | `python -m src.probar_conversaciones` | Sí | Inicio de `src/probar_conversaciones.py` |
| Base de datos `data/*.db` | El bot, al arrancar y atender | No | `docs/DESPLIEGUE_WHATSAPP.md`, secciones 3 y 4 |
| Registros nuevos `data/raw/registros_nuevos.csv` | El comando `#nuevo` en WhatsApp | No | Inicio de `app/formulario_admin.py` |

**Despliegue:** `docs/DESPLIEGUE_WHATSAPP.md`. La opción A es tu equipo con ngrok; la B es Docker, sin probar. Qué modelo usa el bot lo decide `MODELO_PATH` (sección 3) y lo carga `app/modelo.py`.

**Lo que falta:** la explicación está repartida y no hay una guía que lleve de cero al bot funcionando. Es el punto 1. El reentrenamiento de BETO ya tiene la suya (`docs/REENTRENAR_BETO.md`), pero el README todavía no la enlaza.

## Parte B · Pendientes

### 1. Guía única de generación y despliegue
- **Problema:** lo descrito arriba.
- **Propuesta:** crear `docs/GENERACION_Y_DESPLIEGUE.md` con el orden dataset → ajuste → M3 → BETO → traductor → bot, qué respaldar y cómo recuperarlo en otro equipo.
- **Archivos:** el nuevo documento y un enlace en el README.
- **Listo cuando:** otra persona pueda seguirla en un equipo limpio.
- **Esfuerzo:** bajo · **Prioridad:** alta
- **Decisión:**

### 2. Aviso real al funcionario
- **Problema:** el bot dice «Le avisé a un funcionario», pero solo guarda un evento en la base de datos. No le llega a nadie. Hay que consultar `/api/eventos`.
- **Propuesta:** enviar un WhatsApp a los números de `ADMIN_WA`, o cambiar el texto para no prometerlo. WhatsApp solo permite mensajes libres si el funcionario escribió en las últimas 24 horas.
- **Archivos:** `app/dialogo.py`, `app/main.py`, `app/mensajes.py`
- **Listo cuando:** pedir una persona produzca un aviso comprobado, o el texto diga la verdad.
- **Esfuerzo:** medio · **Prioridad:** alta
- **Decisión:**

### 3. Detectar más peticiones de hablar con una persona
- **Problema:** se detectan 2 de 4 en las conversaciones de prueba.
- **Propuesta:** ampliar las reglas con frases nuevas, sin usar las de prueba.
- **Archivos:** `app/seguridad.py`, `data/seguridad/`
- **Listo cuando:** se mida con frases que no escribió quien hizo las reglas.
- **Esfuerzo:** bajo · **Prioridad:** alta
- **Decisión:**

### 4. Medir las urgencias con frases de otras personas
- **Problema:** con frases escritas después de ampliar las reglas se detectaron 6 de 20. Las cifras posteriores no miden frases nuevas.
- **Propuesta:** que 3 o 4 compañeros escriban unas 10 urgencias y 10 mensajes normales cada uno, sin datos reales. Se mide una vez y se registra. Buscar además una revisión de personal de salud.
- **Archivos:** `data/seguridad/urgencias.csv`, `src/evaluar_urgencias.py`
- **Listo cuando:** haya una cifra independiente en el README.
- **Esfuerzo:** bajo, pero depende del equipo · **Prioridad:** alta
- **Decisión:**

### 5. Privacidad del registro
- **Problema:** `app/main.py` escribe en el registro los primeros 60 caracteres de cada mensaje, y `app/dialogo.py`, las traducciones. Pueden ser datos de salud, incluso de quien no ha dado su autorización. El registro se acumula en `.claude/servidor.log`.
- **Propuesta:** registrar solo la longitud y la acción, y definir cuánto tiempo se conserva. Revisar también el panel local de ngrok, que muestra las peticiones recibidas.
- **Archivos:** `app/main.py`, `app/dialogo.py`
- **Listo cuando:** una prueba confirme que el texto del usuario no aparece en el registro.
- **Esfuerzo:** bajo · **Prioridad:** alta
- **Decisión:**

### 6. Quejas que BETO descarta
- **Problema:** «esa enfermera es muy atravesada» se trata como Otro. M3 de respaldo no lo corrige.
- **Propuesta:** agregar al dataset quejas con vocabulario coloquial de la región y reentrenar M3 y BETO (BETO: `docs/REENTRENAR_BETO.md`). `data/beto/frases_descarte.csv` es solo para medir.
- **Archivos:** `src/generar_dataset_v2.py`, notebooks 04 y 05 (cambia la huella de los datos)
- **Listo cuando:** bajen los descartes en frases nuevas sin empeorar las demás métricas.
- **Esfuerzo:** alto · **Prioridad:** media
- **Decisión:**

### 7. Respuesta a las felicitaciones
- **Problema:** quien felicita recibe «Solo puedo ayudarte con…».
- **Propuesta:** responderle con un agradecimiento. Ojo: BETO también marca como felicitación las quejas del punto 6, así que el texto debería dejar abierta la opción de contar un problema.
- **Archivos:** `app/dialogo.py`, `app/mensajes.py`
- **Listo cuando:** haya pruebas para una felicitación y para una queja confundida con ella.
- **Esfuerzo:** bajo · **Prioridad:** media
- **Decisión:**

### 8. Ordenar el notebook 02
- **Problema:** la sección de BETO está repetida y en medio de la sección 7, un título está dentro de un bloque de código y dice «17 clases» (son 23).
- **Propuesta:** quitar lo repetido, corregir los textos y aclarar que usa otra partición. Se conservan los resultados ejecutados.
- **Archivos:** `notebooks/02_modelado_PQRS.ipynb`
- **Listo cuando:** se lea de corrido en GitHub.
- **Esfuerzo:** bajo · **Prioridad:** media (alta antes de la entrega)
- **Decisión:** ✅ hecho en el commit `e576db2` (otra sesión). Falta solo que lo revises tú en GitHub.

### 9. Wayuunaiki
- **Problema:** con BETO no se ha medido el wayuunaiki; el 69,0 % es de M3. Casi todos los errores venían del traductor.
- **Propuesta:** medir BETO con `src.evaluar_traductor`, recoger frases de salud con hablantes y evaluar si conviene mostrar siempre el menú en los mensajes traducidos.
- **Archivos:** `src/evaluar_traductor.py`, `app/dialogo.py`
- **Listo cuando:** haya una cifra con BETO y frases validadas por hablantes.
- **Esfuerzo:** alto, depende de terceros · **Prioridad:** media
- **Decisión:**

### 10. Token permanente y respaldo de modelos
- **Problema:** el token temporal vence en 24 horas como máximo; ya venció dos veces durante las pruebas. BETO solo tiene una copia de respaldo (`beto_ct2.zip`, en Descargas).
- **Propuesta:** generar el token permanente (guía de despliegue, sección 2) y guardar el zip en Drive. Lo haces tú.
- **Listo cuando:** el bot responda dos días seguidos sin cambiar el token y exista la segunda copia.
- **Esfuerzo:** bajo · **Prioridad:** alta antes de la exposición
- **Decisión:**

### 11. Docker
- **Problema:** el `Dockerfile` no se ha construido ni probado y no incluye BETO: el contenedor usaría M3.
- **Propuesta:** dejarlo como mejora futura, como decidiste. Si se retoma, montar `models/beto/` y usar rutas relativas en su `.joblib`.
- **Esfuerzo:** medio · **Prioridad:** baja
- **Decisión:**

### 12. Cierre académico
- **Problema:** los documentos en LaTeX y la auditoría no reflejan BETO, el respaldo M3 ni las reglas nuevas.
- **Propuesta:** actualizar la auditoría primero y redactar los LaTeX después, con las cifras honestas y sus límites.
- **Listo cuando:** cada cifra del documento apunte a un archivo de `results/`.
- **Esfuerzo:** alto · **Prioridad:** al final, según las fechas del curso
- **Decisión:**

### 13. La partición cambia mucho al agregar un registro
- **Problema:** se encontró al probar el reentrenamiento de BETO. Con un solo registro inventado, train pasa de 5.906 a 5.988 mensajes y test de 1.854 a 1.770. `particion_por_plantilla` baraja las intenciones una tras otra con el mismo generador aleatorio: una plantilla más cambia el reparto de esa intención y el de todas las que siguen en orden alfabético. Las cifras de test de una versión de los datos dejan de ser comparables con las de otra, para M3 y para BETO.
- **Propuesta:** asignar cada plantilla nueva sin mover las que ya estaban; por ejemplo, con un hash de su `plantilla_id`. Hay que hacerlo antes de que se acumulen registros, porque cambia la huella actual y obliga a reentrenar los dos modelos una vez.
- **Archivos:** `src/datos.py`, notebooks 04 y 05 (cambia `ESPERADO`)
- **Listo cuando:** una prueba confirme que agregar un registro no cambia el conjunto de los demás.
- **Esfuerzo:** medio · **Prioridad:** media (alta si se van a cargar muchos registros con `#nuevo`)
- **Decisión:**

## Hecho fuera de la lista
- Reentrenamiento de BETO con los datos del bot: `python -m src.preparar_beto`, notebook 05 con `DATOS_LOCALES = True` y aviso en el log y por WhatsApp cuando BETO queda desactualizado. Guía: `docs/REENTRENAR_BETO.md`. Probado aquí sin GPU (empaquetado, comprobación de huella y avisos); falta una corrida real en Colab.

## Aplazado por decisión tuya
- Aviso fijo «Si es una emergencia, llama al 123» (2026-12-03: «no por ahora»).

## Orden propuesto
1. Puntos 2, 3 y 5: son la misma parte del bot.
2. Punto 1: documentación (el 8 ya está).
3. Puntos 4 y 10 en paralelo, porque dependen de ti y de tus compañeros.
4. Punto 13 antes del 6, porque el 6 agrega datos y reentrena. Después, puntos 7, 6 y 9.
5. Punto 12. El 11 queda para después.

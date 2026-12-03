# Chatbot incluyente de PQRS en salud por WhatsApp

Chatbot de procesamiento de lenguaje natural (NLP) que recibe **Peticiones, Quejas, Reclamos y Sugerencias (PQRS)** de atención en salud por WhatsApp. Está pensado para poblaciones vulnerables de La Guajira: entiende mensajes en **lenguaje simplificado** (personas con baja alfabetización, errores ortográficos, abreviaturas) y reconoce palabras básicas en **wayuunaiki**.

> ⚠️ Proyecto académico. Los modelos se entrenaron con **datos sintéticos** y sus métricas **no representan** el desempeño con usuarios reales. El vocabulario en wayuunaiki está **pendiente de validación por hablantes nativos**.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 1 · Datos y EDA | Fuentes de datos, EDA del corpus español–wayuunaiki, cobertura de salud, glosario, dataset PQRS sintético y su EDA | ✅ `notebooks/01_…` |
| 2 · Desarrollo y modelado | Preprocesamiento, partición sin fuga, baseline + modelo propuesto, ajuste de hiperparámetros, evaluación | ✅ `notebooks/02_…`, `src/` |
| 2 · BETO (BERT en español) | Entrenado en Colab y comparado con M3 (`results/beto/`): cumple los 4 criterios fijados, incluida la latencia en el equipo del bot (p95 78 ms) | ✅ `notebooks/04_…`, `notebooks/05_…`; se activa con `MODELO_PATH`, con M3 de respaldo (`app/modelo.py`) |
| 3 · Integración y despliegue | Bot en WhatsApp Business (Cloud API), API documentada, radicación de PQRS | ✅ `app/`, [`docs/DESPLIEGUE_WHATSAPP.md`](docs/DESPLIEGUE_WHATSAPP.md) |

## Cómo funciona

El usuario escribe al número de WhatsApp; Meta reenvía el mensaje a nuestra API (`POST /webhook`), que decide y responde:

```
mensaje de WhatsApp
   │
   ├─ R0  ¿sin palabras (vacío, solo emojis)?  ──► "No entendí, ¿me cuentas qué necesitas?"
   ├─ R1  ¿alerta clínica (convulsiona, no respira, dolor de pecho, intoxicación,
   │       sangrado, quemaduras, riesgo suicida…)? ──► remitir a urgencias (123)
   │
   ├─ normalización: minúsculas, sin tildes, abreviaturas (q, xq, pa), ortografía (sita→cita),
   │                 wayuunaiki→español con glosario (tottoolu→médico, ayuulii→enfermo)
   ├─ modelo M3: TF-IDF palabras ∪ n-gramas de caracteres ∪ rasgos estructurales → SVM calibrada
   │  (con MODELO_PATH=models/beto/modelo_beto.joblib: BETO, τ 0,70, y M3 de respaldo)
   │
   └─ R2  ¿confianza < τ (0,65)? ──► preguntar con botones: pedir / queja / reclamo / sugerencia
          si no ──► "Entendí que es un reclamo sobre un medicamento que no te entregaron. ¿Es correcto?"
                         │ sí
                         ├─ pide el documento (o "no tengo")
                         └─ radica en SQLite ──► "Tu número de radicado es PQRS-20261119-00001"
```

Conversación de ejemplo:

```
👤 no me han entregado la insulina de mi mama hace 15 dias
🤖 Entendí que es un *reclamo* (un servicio que no te dieron o te dieron mal),
   sobre *un medicamento que no te entregaron*. ¿Es correcto?  1 Sí ✅  2 No ❌
👤 si
🤖 Para registrar tu solicitud necesito tu número de documento. Si no lo tienes, escribe *no tengo*.
👤 1.234.567.890
🤖 ✅ Listo. Registramos tu reclamo. Tu número de radicado es: *PQRS-20261119-00001*
   Te responderemos en máximo 15 días hábiles.
```

Además: las reglas de urgencia y de "hablar con un agente" funcionan en **cualquier** momento; "aa" (sí en wayuunaiki) sirve para confirmar; `cancelar` reinicia; las notas de voz reciben un aviso; el usuario puede preguntar por su radicado ("como va el PQRS-…"); y un funcionario responde las PQRS desde la API y el usuario recibe el aviso por WhatsApp.

## Resultados

Dataset actual: **10.728 mensajes** sintéticos de **309 plantillas**, 5 tipos de PQRS y 24 intenciones (23 que aprende el modelo más 30 mensajes sin contenido para la regla R0). La partición es **por plantilla** (20 % test, 20 % validación de cada intención), de modo que validación y test solo tienen **plantillas nunca vistas en entrenamiento**; el test externo son 68 mensajes redactados a mano.

F1-macro en la clasificación del **tipo de PQRS** (5 clases). Modelo reentrenado el 2026-11-30 con los hiperparámetros reajustados sobre el dataset actual (`python -m src.ajustar` y `python -m src.entrenar`):

| Modelo | F1 train | F1 val | AUC val | F1 test | F1 externo | F1 test (10 particiones) | F1 externo (10 particiones) |
|---|---|---|---|---|---|---|---|
| M0 · Clase mayoritaria | 0,113 | 0,088 | 0,500 | 0,103 | 0,087 | — | — |
| M1 · Baseline: TF-IDF palabras + regresión logística | 1,000 | 0,880 | 0,988 | 0,773 | 0,828 | 0,883 ± 0,041 | 0,832 ± 0,039 |
| M2 · TF-IDF + Naive Bayes complementario | 0,996 | 0,797 | 0,993 | 0,737 | 0,743 | 0,829 ± 0,045 | 0,774 ± 0,026 |
| M3 · TF-IDF + SVM calibrada (respaldo del bot) | 0,999 | 0,824 | 0,992 | 0,750 | 0,785 | 0,872 ± 0,042 | 0,852 ± 0,029 |
| **M4 · BETO** (modelo del bot con `MODELO_PATH`; media de 3 semillas, `results/beto/`) | 1,000 | **0,932** | — | **0,938** | **0,957** | **0,972 ± 0,013** | **0,969 ± 0,011** |

- **Hiperparámetros** (GridSearchCV con `GroupKFold` por plantilla, solo sobre train; bitácora en `results/experimentos.csv`): M1 `C=10`, unigramas; M2 `alpha=0,3`; M3 `C=0,1`, n-gramas de caracteres 3–5.
- **M1 y M3 están empatados dentro de la variación.**
  - M1 es mejor en la partición principal y en plantillas no vistas (0,883 frente a 0,872 en 10 particiones).
  - M3 es mejor en el test externo (0,852 frente a 0,832).
  - Entre los modelos clásicos se eligió M3 porque sus probabilidades calibradas alimentan la regla R2 y sus n-gramas de caracteres toleran errores de escritura.
  - Ojo: el test externo ya no es independiente, porque el generador del dataset parafrasea algunos de sus errores.
- **BETO supera a los modelos clásicos** en validación, test y externo, y cumplió los 4 criterios fijados antes de medirlo (`notebooks/04_beto_colab.ipynb`). Su cifra externa es algo optimista: la tasa de aprendizaje se eligió viendo test y externo del notebook 02.
- **Sobreajuste:** M1, M2 y M3 llegan a F1 ≈ 1,0 en train y caen a 0,74–0,77 en test (brecha ≈ 0,23–0,26); BETO cae a 0,94 (brecha ≈ 0,06). Los modelos memorizan las plantillas; la brecha refleja la **poca diversidad de los datos sintéticos**. Se ve en `results/figuras/f1_por_modelo.png`.
- **Punto débil de M3: la clase *Otro*** (saludos, agradecimientos, fuera de dominio): recall 0,30 en test (`results/figuras/matrices_confusion_m3.png`). Las demás: Petición 0,76, Queja 0,76, Reclamo 0,99, Sugerencia 0,91.
- **Umbral τ = 0,65:** se elige en validación como el menor τ con ≥ 95 % de exactitud en lo que el bot decide solo. Con ese valor decide solo en el 88 % de los mensajes de validación, con 96 % de exactitud; el resto lo resuelve preguntando (`results/umbral_tau.csv`).
- La **intención fina** (23 clases) todavía no se evalúa en `src/entrenar.py`. El bot la usa solo para redactar la confirmación, que el usuario siempre valida.
- **Prueba de punta a punta con M3** (`python -m src.probar_conversaciones`: 99 mensajes y 35 conversaciones escritos aparte, que no se usan para entrenar):
  - exactitud del tipo 92,0 % (F1-macro 0,919); con el modelo anterior, 85,1 %;
  - el bot decide solo en el 89 % de las PQRS, con 95,5 % de exactitud;
  - 35 de 35 conversaciones terminan como se espera;
  - urgencias detectadas: 6 de 8.
  - Con BETO y las reglas de urgencia ampliadas (`results/conversaciones/20261202-2354_ed5919a65bbd`): exactitud del tipo 98,9 % (F1-macro 0,986) y 35 de 35 conversaciones. Su 8 de 8 en urgencias no mide generalización (ver Limitaciones).
- **Wayuunaiki** (`python -m src.evaluar_traductor`, con wayuunaiki generado por el traductor a partir de esos mensajes, como aproximación): el tipo se acierta en el 37,9 % con solo el glosario y en el 69,0 % con el traductor wayuunaiki → español (`app/traductor_wayuu.py`).
- `notebooks/02_modelado_PQRS.ipynb` se ejecutó con el dataset actual, pero con su propia partición (87 / 6 / 7 %), así que sus métricas no son comparables con estas; los valores vigentes son los de `results/`, que regeneran `python -m src.ajustar` y `python -m src.entrenar`.

Bitácora de experimentos: `results/experimentos.csv` · métricas: `results/resultados_modelos.csv` · figuras: `results/figuras/`.

## Estructura

```text
data/
  raw/                pqrs_salud_sintetico.csv, pqrs_test_externo.csv, glosario_salud_esp_way.csv
  external/           corpus wayuu.zip (no versionado; ver data/README.md)
notebooks/
  01_EDA_corpus_wayuu_y_PQRS.ipynb    Fase 1: fuentes, EDA, calidad de datos, glosario, dataset PQRS
  02_modelado_PQRS.ipynb              Fase 2: preprocesamiento, modelos, ajuste, evaluación, BETO
  03_traductor_wayuu_colab.ipynb      Fase 3: conversión del traductor wayuunaiki → español de Uniandes (Colab)
  04_beto_colab.ipynb                 Fase 3: BETO con la partición y la regla τ del bot, frente a M1 y M3 (Colab, GPU)
  05_beto_ct2_colab.ipynb             Fase 3: BETO convertido a CTranslate2 int8, para usarlo en CPU sin torch (Colab, GPU)
app/                  Fase 3: chatbot de WhatsApp
  main.py             API FastAPI: webhook de WhatsApp, /api/clasificar, /api/pqrs (admin), /health
  modelo.py           modelo del bot (M3 o BETO con M3 de respaldo)
  desarrollo.py       servidor de desarrollo: se reinicia solo al cambiar el .env o el código
  dialogo.py          conversación: clasificar → confirmar / menú → documento → radicar; consultar radicado
  seguridad.py        reglas de urgencia y de agente (basadas en las de la rama Whatsapp-Api-integracion)
  mensajes.py         textos en lenguaje sencillo
  almacen.py          SQLite: PQRS, estado de conversaciones, eventos, mensajes procesados
  whatsapp.py         cliente de la Cloud API y verificación de firma de Meta
  simular.py          conversación de prueba en la terminal, sin Meta
src/
  config.py           rutas, clases, hiperparámetros elegidos, umbral τ
  generar_dataset.py  generador reproducible del dataset sintético
  preprocesamiento.py normalización, glosario wayuunaiki, rasgos estructurales
  datos.py            limpieza, deduplicación, partición por plantilla sin fuga
  modelos.py          M0, M1, M2, M3
  evaluacion.py       métricas, 10 particiones, curva del umbral τ
  bot.py              clasificador con reglas R0/R1/R2 (Fase 2)
  ajustar.py          ajuste de hiperparámetros (CV agrupada por plantilla) → results/experimentos.csv
  entrenar.py         entrena, evalúa (incl. brecha train-test), elige τ y guarda models/modelo_pqrs_m3.joblib
  figuras.py          figuras de results/figuras/
  predecir.py         clasifica mensajes desde la terminal
tests/
  test_preprocesamiento.py, test_datos.py, test_modelos.py   Fase 2
  test_bot_whatsapp.py  reglas de seguridad, diálogo, webhook y API
results/              métricas, bitácora y figuras
models/               modelo entrenado (no versionado; se regenera)
docs/
  DESPLIEGUE_WHATSAPP.md   conectar el bot a un número de WhatsApp
Dockerfile            imagen del servicio (entrena el modelo al construirse)
.env.example          variables de entorno necesarias (copiar a .env)
```

## Instalación y uso

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.ajustar              # (opcional) reajusta hiperparámetros, ≈ 4 min; copiar los mejores a src/config.py
python -m src.entrenar             # entrena, evalúa y guarda el modelo (≈ 2 min en CPU; --rapido omite las 10 particiones)
python -m pytest                   # 239 pruebas (las del bot se omiten si no hay modelo entrenado)
python -m app.simular              # conversar con el bot en la terminal, sin WhatsApp
```

### Chatbot en WhatsApp

```bash
cp .env.example .env               # completar credenciales de Meta
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API documentada en `http://localhost:8000/docs`. Para conectarlo a un número de WhatsApp real (app de Meta, token, URL pública con ngrok/cloudflared o Docker, webhook) sigue **[docs/DESPLIEGUE_WHATSAPP.md](docs/DESPLIEGUE_WHATSAPP.md)**.

| Endpoint | Uso |
|---|---|
| `GET /webhook` | verificación del webhook por Meta |
| `POST /webhook` | mensajes entrantes de WhatsApp (firma `X-Hub-Signature-256` verificada) |
| `POST /api/clasificar` | clasificar un texto (prueba del modelo, no radica) |
| `GET /api/pqrs`, `GET /api/pqrs/{radicado}`, `GET /api/pqrs/resumen` | consultar PQRS (cabecera `X-Admin-Token`) |
| `PATCH /api/pqrs/{radicado}` | cambiar estado / responder; avisa al usuario por WhatsApp |
| `GET /api/eventos` | urgencias detectadas, solicitudes de agente, notas de voz |
| `GET /health` | estado del servicio |

`python -m src.generar_dataset` regenera las primeras 3.165 filas del CSV versionado (plantillas, ruido y audio transcrito) con la semilla por defecto; hay una prueba que lo verifica. ⚠️ Sin `--salida` **reemplaza el CSV completo por solo esas 3.165 filas**: usa `--salida otro.csv`, o `generar_dataset_v2` para tener el dataset entero. Las 7.563 filas de la ampliación (`fuente = sintetico_combinatorio_v2`) las genera `python -m src.generar_dataset_v2`, que **sobrescribe** `data/raw/pqrs_salud_sintetico.csv` con las 10.728 filas (las 3.165 primeras más la ampliación). Con los valores por defecto reproduce el archivo versionado byte a byte (comprobado el 2026-12-02; esta parte aún no tiene prueba automática).

Para ejecutar el notebook 01 se necesita el corpus en `data/external/wayuu.zip`. El modelo BETO (notebook 02, §8) se ejecuta en Google Colab con GPU cambiando `RUN_BERT = True`; esa sección usa su propia partición. La comparación con el protocolo del bot está en `notebooks/04_beto_colab.ipynb`: se abre en Colab con GPU, se ejecuta completo y sus salidas se miden aquí con `python -m src.tabla_predicciones construir results/beto` y `python -m src.probar_conversaciones --modelo models/beto_tabla.joblib`, sin instalar torch. Ese modelo «tabla» solo conoce los textos de prueba. Para usar BETO con mensajes nuevos, `notebooks/05_beto_ct2_colab.ipynb` lo convierte a CTranslate2; `beto_ct2.zip` se descomprime en `models/beto/` y `python -m src.evaluar_beto` comprueba que prediga lo mismo que PyTorch y mide latencia y memoria.

**BETO en el bot.** Se activa con `MODELO_PATH=models/beto/modelo_beto.joblib` en el `.env` y se desactiva quitando esa línea. Si BETO no carga o falla, responde M3. Si BETO va a descartar un mensaje como *Otro* (y no es un saludo), M3 también debe verlo como *Otro* sin dudar; si no, el bot ofrece el menú. Límites medidos:

- Con 46 frases nuevas escritas para esto (`data/beto/frases_descarte.csv`, `python -m src.evaluar_beto --descartes`), la consulta a M3 **no rescató** ninguna de las 2 quejas que BETO descarta («esa enfermera es muy atravesada»): los dos modelos fallan en lo mismo, porque comparten los datos. Envió al menú 1 de los 22 mensajes que sí eran *Otro*.
- En las predicciones de test del notebook 04 rescató 2 de las 4 PQRS descartadas, pero habría enviado al menú 141 de 181 mensajes *Otro*, casi todos felicitaciones de plantillas que M3 no había visto. Los modelos finales sí las vieron.
- `#nuevo` reentrena M3 (el respaldo), no BETO: para BETO hay que volver a correr el notebook 05 con los datos publicados y su nueva huella (`python -m src.tabla_predicciones huella`).

## Limitaciones

- Datos sintéticos generados por plantillas: vocabulario reducido y métricas optimistas. La ampliación a 10.728 mensajes es combinatoria (mismas ideas con otras palabras), así que suma menos diversidad de la que sugiere el tamaño.
- En M3, la clase *Otro* (saludos, agradecimientos, fuera de dominio) es la más débil: tiende a tratarla como queja. BETO la reconoce, pero casi nunca duda y descarta con confianza alta algunas PQRS muy cortas («pésima atención», «cita odontología»).
- El test externo lo redactó el mismo equipo que diseñó las plantillas.
- Glosario wayuunaiki pequeño y sin validar; faltan términos clave (*hospital, cita, vacuna, salud*).
- La regla de urgencias es una lista de frases, no un modelo: no reemplaza el triage.
  - Medición del 2026-12-02 (`python -m src.evaluar_urgencias`, frases escritas por Claude, sin usuarios reales ni revisión clínica): con 20 urgencias redactadas **después** de ampliar las reglas detectó **6 de 20** (las reglas anteriores, 3 de 20). Es la cifra más honesta, aunque esas frases buscaban fallos a propósito.
  - Tras corregir con esas mismas frases detecta 19 de 20, y 8 de 8 en las conversaciones de prueba, cuyos fallos ya se conocían: esas cifras **no miden generalización**. La próxima medición necesita frases de otras personas.
- El bot no transcribe notas de voz todavía; con el número de prueba de Meta solo atiende a 5 números registrados.
- Fuera de las 24 h desde el último mensaje del usuario, WhatsApp exige plantillas aprobadas para escribirle (no implementado).

## Fuentes de datos

Ver [`data/README.md`](data/README.md): corpus español–wayuunaiki (Universidad de los Andes), vocabulario de enfermedades del Portal UNICISO (Kelly Johana López Epieyu y Sharol Robles Epieyu) y normativa colombiana de PQRS.

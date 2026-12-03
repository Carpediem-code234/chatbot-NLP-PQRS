# Reentrenar BETO con datos nuevos

El bot usa dos modelos (ver `app/modelo.py`):

| Modelo | Dónde se entrena | Cómo se actualiza |
|---|---|---|
| **M3** (TF-IDF + LinearSVC, respaldo) | En el equipo del bot, en 1–2 minutos | Solo: `#nuevo` por WhatsApp lo reentrena y recarga sin reiniciar. A mano: `python -m src.entrenar --rapido` |
| **BETO** (principal) | En Colab, con GPU (en este equipo tardaría horas) | Los pasos de esta guía |

Cuando un administrador agrega un registro con `#nuevo`, el bot le avisa que BETO quedó igual. Al arrancar, el bot también compara los datos con los que se entrenó BETO y deja un aviso en el log si son otros:

```
BETO se entrenó con otros datos (huella …; los actuales: …). Para ponerlo al día: …
```

## 1. Empaquetar los datos (equipo del bot)

```bash
python -m src.preparar_beto
```

Escribe `data/beto/datos_beto.zip` con los CSV de `data/raw/` (incluido `registros_nuevos.csv`, que no se sube a GitHub) y un manifiesto con el tamaño de cada partición y su **huella**. El zip no se versiona: puede llevar textos que escribieron los administradores. Súbelo solo a tu propia sesión de Colab.

## 2. Entrenar y convertir (Colab)

1. Abre `notebooks/05_beto_ct2_colab.ipynb` en Colab con GPU T4 (*Entorno de ejecución → Cambiar tipo de entorno*).
2. En la sección 1, pon `DATOS_LOCALES = True`.
3. *Entorno de ejecución → Ejecutar todo* y sube `datos_beto.zip` cuando lo pida.

El notebook:
- comprueba que obtiene la **misma huella** que el equipo local; si no, se detiene;
- si los datos cambiaron, vuelve a elegir la **temperatura** y el **τ** en validación con el procedimiento del notebook 04 (3 semillas, mediana). Para eso entrena 6 modelos más, unos 8 minutos;
- entrena los dos modelos finales con todos los datos, los convierte a int8 y comprueba que las predicciones no cambien;
- descarga `beto_ct2.zip`, con la temperatura, el τ y la huella de los datos.

En total, unos 15 minutos en una T4.

## 3. Instalar (equipo del bot)

Con el zip en `~/Descargas`:

```bash
mv models/beto models/beto_anterior_$(date +%Y%m%d-%H%M)
```

```bash
mkdir -p models/beto && unzip -o ~/Descargas/beto_ct2.zip -d models/beto
```

```bash
python -m src.evaluar_beto
```

```bash
python -m src.preparar_beto --estado
```

`evaluar_beto` repite la comprobación de fidelidad en este procesador, mide latencia y memoria, y arma `models/beto/modelo_beto.joblib`. `--estado` debe decir «BETO está al día». Antes de dejarlo en el bot, repite las conversaciones de prueba:

```bash
python -m src.probar_conversaciones --modelo models/beto/modelo_beto.joblib
```

Y reinicia el bot. Con `python -m app.desarrollo` basta con guardar el `.env` sin cambios.

**Para volver atrás:** borra `models/beto`, renombra la copia `models/beto_anterior_…` a `models/beto` y reinicia el bot.

## Qué no cambia

- `data/conversaciones_prueba.json` no se usa para entrenar ni para elegir la temperatura o el τ. Solo sirve para comparar.
- Con `DATOS_LOCALES = False`, el notebook reproduce los modelos del notebook 04 con los datos de GitHub.

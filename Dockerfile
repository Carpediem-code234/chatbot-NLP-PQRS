# Imagen del servicio del chatbot PQRS (FastAPI + WhatsApp Cloud API).
#
# ⚠️ MEJORA PENDIENTE: este archivo NO se ha construido ni probado. Se deja preparado para desplegar el bot en un
#    servidor (Render, Railway, Fly.io o una VM) con una URL fija, en lugar de ngrok y el computador personal.
#
# Construir:
#   docker build -t pqrs-bot .
# Ejecutar (el .env NO se copia a la imagen; se pasa al arrancar):
#   docker run -d --name pqrs-bot -p 8000:8000 --env-file .env -e DB_PATH=/srv/datos/pqrs.db \
#       -v pqrs-datos:/srv/datos \
#       -v "$PWD/models/traductor_wayuu:/srv/models/traductor_wayuu:ro" \
#       pqrs-bot
#
# Notas:
#   • --env-file de Docker NO entiende comentarios al final de la línea (VAR=valor  # comentario): el comentario
#     quedaría dentro del valor. En el .env que se use aquí, cada comentario debe ir en su propia línea.
#   • -e DB_PATH=... va después de --env-file para que la base quede en el volumen aunque el .env traiga otra ruta.
#   • El traductor wayuunaiki (≈ 620 MB) no se mete en la imagen: se monta en solo lectura. Si no se monta, el bot
#     funciona igual con el glosario. Si se volvió a descomprimir el .zip de Colab, antes de montarlo ejecutar
#     python -m src.reparar_traductor (ver app/traductor_wayuu.py).
#   • El modelo de PQRS se entrena al construir la imagen con los datos actuales de data/raw/. Lo que se agregue
#     con #nuevo y los reentrenamientos se pierden al recrear el contenedor (no están en el volumen).

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DB_PATH=/srv/datos/pqrs.db \
    TRADUCTOR_WAYUU_DIR=/srv/models/traductor_wayuu

WORKDIR /srv

# Solo las dependencias del servicio: se omiten las de notebooks, gráficos y pruebas
COPY requirements.txt .
RUN grep -vE "^(jupyter|nbconvert|ipykernel|matplotlib|seaborn|pytest)\b" requirements.txt > requirements-servicio.txt \
    && pip install -r requirements-servicio.txt

COPY src/ src/
COPY app/ app/
COPY data/raw/ data/raw/

# El modelo se entrena al construir la imagen: no hace falta versionar el .joblib
RUN python -m src.entrenar --rapido

# Usuario sin privilegios; solo puede escribir en la base, los modelos y los datos nuevos
RUN useradd --create-home --uid 1000 bot \
    && mkdir -p /srv/datos /srv/models/traductor_wayuu \
    && chown -R bot:bot /srv/datos /srv/models /srv/data /srv/results
USER bot

VOLUME ["/srv/datos"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Despliegue del chatbot en WhatsApp Business (Cloud API)

Guía paso a paso para conectar el bot a un número de WhatsApp real. Tiempo estimado: 30–45 minutos la primera vez.
Se probó de punta a punta el **2026-11-30** con el número de prueba de Meta y un túnel de ngrok (opción A del paso 4).

```
WhatsApp del usuario ──► Meta (Cloud API) ──POST /webhook──► nuestro servidor (FastAPI)
                                                                │ permiso de datos → reglas de seguridad →
                                                                │ [traductor wayuunaiki] → modelo M3 → diálogo → SQLite
WhatsApp del usuario ◄── Meta (Graph API) ◄──POST /messages─────┘   (texto o botones)
```

## 0. Requisitos

- Cuenta en **Meta for Developers** (<https://developers.facebook.com>) y un portafolio de **Meta Business**.
- Un celular con WhatsApp para recibir las pruebas.
- El proyecto instalado (`pip install -r requirements.txt`) y el modelo entrenado (`python -m src.entrenar`).
- Una **URL pública con HTTPS** que apunte a tu servidor (paso 4).
- *(Opcional)* El **traductor wayuunaiki → español** en `models/traductor_wayuu/`. Se prepara con
  `notebooks/03_traductor_wayuu_colab.ipynb` (Google Colab). Sin él, el bot entiende el wayuunaiki solo palabra por
  palabra con el glosario. **Si vuelves a descomprimir el `.zip` de Colab, ejecuta después `python -m src.reparar_traductor`**:
  el conversor deja el vocabulario corrido una posición y el traductor se niega a cargar hasta repararlo.

## 1. Crear la app de Meta y obtener el número de prueba

1. developers.facebook.com → **Mis apps → Crear app** → caso de uso **"Conectarte con los clientes a través de WhatsApp"**.
2. En **WhatsApp → Configuración de la API** (API Setup) verás:
   - un **número de prueba** de Meta (remitente, campo **"De"**): es al que se le escribe para probar,
   - el **Identificador del número de teléfono** → `PHONE_NUMBER_ID`,
   - el **Identificador de la cuenta de WhatsApp Business** (WABA ID): se usa en el paso 5.6,
   - el botón **Generar token de acceso** → token temporal: **caduca en unas horas (24 como máximo)**.
3. En **"Para" (To)** agrega tu celular y confírmalo con el código. Con el número de prueba solo se puede escribir a **hasta 5 números** registrados así: agrega los de los evaluadores.

## 2. Token permanente (para que el bot no deje de funcionar al día siguiente)

1. business.facebook.com → **Configuración del negocio → Usuarios → Usuarios del sistema → Agregar** (rol Administrador).
2. **Asignar activos** → tu app → control total.
3. **Generar token** → selecciona la app y los permisos `whatsapp_business_messaging` y `whatsapp_business_management`.
4. Copia el token → `WA_TOKEN`.

## 3. Archivo `.env`

```bash
cp .env.example .env
```

| Variable | De dónde sale |
|---|---|
| `WA_TOKEN` | paso 2 (o el temporal del paso 1 para probar) |
| `PHONE_NUMBER_ID` | paso 1 |
| `VERIFY_TOKEN` | **lo inventas tú** (p. ej. `pqrs-guajira-2026`); lo escribirás igual en Meta |
| `APP_SECRET` | Configuración de la app → **Básica → Clave secreta de la app** |
| `ADMIN_TOKEN` | lo inventas tú; protege `/api/...` |
| `GRAPH_VERSION` | versión de la Graph API (por defecto `v23.0`) |
| `DB_PATH` | ruta de la base SQLite. Si es relativa, se cuenta desde la carpeta donde lanzas `uvicorn` |
| `MINUTOS_SESION` | minutos sin respuesta tras los que se cierra una conversación (30) |
| `MINUTOS_AVISO` | minutos sin respuesta tras los que el bot pregunta "¿sigues ahí?" (10) |
| `USAR_TRADUCTOR_WAYUU` | `1` usa el traductor si está instalado; `0` lo desactiva |
| `MODELO_PATH` | *(opcional)* modelo del bot. Vacía: M3. `models/beto/modelo_beto.joblib`: BETO con M3 de respaldo. Una ruta relativa se cuenta desde la raíz del proyecto |
| `ADMIN_WA` | *(opcional)* números `57XXXXXXXXXX` separados por coma que pueden usar `#nuevo`. Sin ella, `#nuevo` queda desactivado |

- `.env` está en `.gitignore`: **nunca lo subas al repositorio**.
- El servicio lee el `.env` **al arrancar**: si lo cambias (por ejemplo, un token nuevo), **reinicia el servidor**.
  Mientras desarrollas, `python -m app.desarrollo` (en vez de `uvicorn`) lo reinicia solo al cambiar el `.env` o un `.py` de `app/` o `src/`.

## 4. Levantar el servidor con una URL pública

### Opción A · En tu computador + túnel (para la demo)

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

En otra terminal, expón el puerto con HTTPS. Cualquiera de estas dos:

```bash
ngrok http 8000                                    # requiere cuenta gratuita en ngrok.com
cloudflared tunnel --url http://localhost:8000     # sin cuenta; URL *.trycloudflare.com
```

Copia la URL `https://…` que aparece:

- **La de ngrok** con cuenta gratuita es un dominio fijo (`*.ngrok-free.dev`): se mantiene aunque reinicies el túnel.
- **La de cloudflared** cambia cada vez; si cambia, actualízala en Meta (paso 5).

El computador y las dos terminales deben quedar abiertos durante la demo.

### Opción B · En un servidor con Docker (⚠️ mejora pendiente: el `Dockerfile` aún no se ha construido ni probado)

Para que funcione sin tu computador, con una URL fija (Render, Railway, Fly.io, una VM):

```bash
docker build -t pqrs-bot .
docker run -d --name pqrs-bot -p 8000:8000 --env-file .env -e DB_PATH=/srv/datos/pqrs.db \
    -v pqrs-datos:/srv/datos \
    -v "$PWD/models/traductor_wayuu:/srv/models/traductor_wayuu:ro" \
    pqrs-bot
```

- **Base de datos:** el volumen `pqrs-datos` la conserva entre reinicios. `-e DB_PATH=...` va después de `--env-file` para que la base quede en el volumen aunque tu `.env` traiga otra ruta.
- **Comentarios en el `.env`:** `--env-file` de Docker no entiende comentarios al final de la línea (`VAR=valor  # comentario`): el comentario quedaría dentro del valor. Cada comentario debe ir en su propia línea.
- **Traductor:** se monta en solo lectura (la línea `-v .../traductor_wayuu`). Si no lo tienes, quita esa línea y el bot usará el glosario.
- **Modelo:** se entrena al construir la imagen, con los datos de `data/raw/`. Lo que se agregue con `#nuevo` se pierde al recrear el contenedor. Es M3: BETO no está en la imagen y su `.joblib` guarda rutas de este equipo. Con `MODELO_PATH` apuntando a BETO, el contenedor usaría M3 y lo diría en el registro.
- **Imagen:** solo instala las dependencias del servicio (no jupyter, gráficos ni pytest) y corre con un usuario sin privilegios.

Comprueba que responde: `https://TU-URL/health` → `{"ok": true}`.

## 5. Configurar el webhook en Meta

1. App → **WhatsApp → Configuración** → **Webhook → Editar**.
   *Ojo:* no uses el producto genérico **"Webhooks"** con el objeto **User**. Si entras por ahí, el objeto correcto es **Whatsapp Business Account**.
2. **URL de devolución de llamada**: `https://TU-URL/webhook`
3. **Token de verificación**: el mismo `VERIFY_TOKEN` del `.env`.
4. **Verificar y guardar**. Meta hace un `GET /webhook` y el servidor responde el reto (en la consola verás `GET /webhook … 200`).
   Si abres esa URL en el navegador verás `{"detail":"verify_token incorrecto"}`: es normal, el navegador no envía el token.
5. En **Campos del webhook**, **suscríbete a `messages`**.
   - El botón **Probar** envía un mensaje de ejemplo desde un número ficticio de Meta.
   - Debe llegar un `POST /webhook … 200` al servidor.
   - La respuesta del bot a ese número falla con `recipient not in allowed list`, y es normal: es un número de mentira.
6. **Suscribe tu app a la cuenta de WhatsApp Business.** Si «Probar» funciona pero los mensajes reales de tu celular **no llegan**, tu app no está suscrita: solo lo está la app interna de Meta que envía los mensajes de prueba. Revísalo y corrígelo con el WABA ID del paso 1:

   ```bash
   # ¿Qué apps reciben los mensajes? Si solo aparece "WA DevX Webhook Events 1P App", falta la tuya
   curl -s -H "Authorization: Bearer $WA_TOKEN" "https://graph.facebook.com/v23.0/WABA_ID/subscribed_apps"
   # Suscribir tu app (una sola vez); debe responder {"success":true}
   curl -s -X POST -H "Authorization: Bearer $WA_TOKEN" "https://graph.facebook.com/v23.0/WABA_ID/subscribed_apps"
   ```

## 6. Probar

Desde un celular registrado en el paso 1, escribe **al número de prueba** (el de "De"):

```
hola                                         → pide el permiso de datos: [✅ Acepto] [❌ No acepto] [📄 Leer más]
(toca Acepto)                                → menú: [📝 Poner una PQRS] [🔎 Ver mi trámite] [👤 Con una persona]
(toca Poner una PQRS)                        → "Cuéntame con tus palabras qué pasó…"
no me han entregado la insulina de mi mamá   → "Entendí que es un reclamo…" [✅ Sí] [❌ No]
(toca Sí)                                    → pide el número de documento
12345678                                     → radicado PQRS-AAAAMMDD-NNNNN y "¿Necesitas algo más?"
```

Cada mensaje con botones trae también las opciones numeradas: se puede tocar el botón o escribir 1, 2, 3. Más casos para la demo:

| Escribe | Qué debe pasar |
|---|---|
| `mi bebe convulsiona` | aviso de emergencia (123), en cualquier momento, **aun sin haber dado el permiso** |
| `No acepto` (al pedir el permiso) | no guarda nada y sugiere otro canal; `acepto` después lo reactiva |
| `revocar` | retira el permiso; el bot lo vuelve a pedir |
| `agente` o el botón «Con una persona» | aviso de que un funcionario escribirá *(ver limitaciones)* |
| `lo de la otra vez` | menú de tipos 1-4 (el modelo no está seguro) |
| `jamaya, mi hijo ayuulii y no hay tottoolu` | saludo en wayuunaiki + confirmación del tipo |
| una oración completa en wayuunaiki (3+ palabras), p. ej. `Mütsiiyasü tü o'oojüleekalü otta nnojotsü wüin.` | con el traductor: «🌐 Traduje tu mensaje del wayuunaiki así: «…»» y luego clasifica la traducción |
| `KIERO SITA PAL DOTOR` | petición de cita |
| `como va el PQRS-…` | estado del radicado y "¿Necesitas algo más?" |
| `anular` o `eliminar` | pide confirmar y deja la PQRS como **anulada** (no se borra) |
| `hola` a mitad de un trámite | saluda y repite la pregunta pendiente |
| `chao` mientras pide el documento | radica sin documento, da el radicado y se despide |
| `chao` antes de confirmar el tipo | se despide avisando que **no** quedó registrada |
| no responder 10 minutos a mitad de un trámite | "⏰ ¿Sigues ahí?"; a los 30, cierra (y radica si ya se había confirmado el tipo) |
| una nota de voz | explica que aún no escucha audios |
| `cancelar` | cancela lo que estaba en curso |

Para medir el bot sin WhatsApp, con mensajes etiquetados: `python -m src.probar_conversaciones` (y `python -m src.evaluar_traductor` para el wayuunaiki).

## 7. Gestionar las PQRS (funcionario)

Documentación interactiva en `https://TU-URL/docs`: cada endpoint de administración tiene un campo `x-admin-token` donde pegas tu `ADMIN_TOKEN`. Desde la terminal:

```bash
curl -H "X-Admin-Token: $ADMIN_TOKEN" https://TU-URL/api/pqrs
curl -H "X-Admin-Token: $ADMIN_TOKEN" https://TU-URL/api/pqrs/resumen
curl -H "X-Admin-Token: $ADMIN_TOKEN" "https://TU-URL/api/eventos?tipo=urgencia"
curl -H "X-Admin-Token: $ADMIN_TOKEN" https://TU-URL/api/consentimientos        # prueba de las autorizaciones
curl -X PATCH -H "X-Admin-Token: $ADMIN_TOKEN" -H "Content-Type: application/json" \
     -d '{"estado": "respondida", "respuesta": "Ya puede reclamar su medicamento en la farmacia."}' \
     https://TU-URL/api/pqrs/PQRS-20261119-00001
```

- **Aviso al usuario:** el `PATCH` le avisa por WhatsApp.
- **Estados posibles:** `radicada`, `en_tramite`, `respondida`, `cerrada` y `anulada` (cuando el usuario desiste).
- **Mensajes en wayuunaiki:** la PQRS guarda el texto original en `descripcion` y la traducción automática en `traduccion`.

## Problemas frecuentes

| Síntoma | Causa probable |
|---|---|
| Meta dice que no pudo validar la URL | `VERIFY_TOKEN` distinto, servidor apagado, túnel cerrado o URL sin `https`/sin `/webhook` |
| Cambié el `.env` y no pasa nada | el servidor lo leyó al arrancar: reinícialo |
| «Probar» funciona pero no llegan los mensajes del celular | la app no está suscrita a la cuenta de WhatsApp Business (paso 5.6) |
| No llega nada al servidor | no te suscribiste al campo `messages` (paso 5.5), cambió la URL del túnel o el túnel se cerró |
| El bot recibe pero no responde; en consola `WhatsApp respondió 401` (código 190) | token vencido: genera otro o usa el permanente del paso 2, y reinicia |
| `WhatsApp respondió 400 … recipient not in allowed list` (131030) | el celular no está registrado en "Para" (paso 1.3); con «Probar» es normal |
| `firma inválida` en consola | `APP_SECRET` incorrecto |
| En el registro: `No se pudo cargar el traductor wayuunaiki (vocabulario desalineado…)` | se volvió a descomprimir el `.zip` de Colab: `python -m src.reparar_traductor` |
| El aviso del `PATCH` no llega | WhatsApp solo permite mensajes libres **dentro de las 24 h** siguientes al último mensaje del usuario; fuera de esa ventana se necesita una plantilla aprobada (no implementado) |

## Limitaciones conocidas

- **Número de prueba:** máximo 5 destinatarios. Para usuarios reales se necesita un número propio verificado y la verificación del negocio en Meta.
- **Hablar con una persona:** el bot dice que avisó a un funcionario, pero **solo registra el evento**: no envía ningún aviso a nadie todavía.
- **Notas de voz:** no se transcriben todavía (se registran como evento `audio`).
- **Urgencias:** la regla es una lista de frases y **no reemplaza el triage médico**. En las pruebas no detectó 2 de 8 urgencias escritas de otra forma.
- **Wayuunaiki:**
  - Las respuestas del bot siguen en español salvo el saludo: el catálogo `app/mensajes_wayuu.py` espera textos escritos y validados por hablantes.
  - El traductor (NLLB-200 de la Universidad de los Andes, AmericasNLP 2024) tiene un chrF++ de unos 31 al traducir al español, así que se equivoca en detalles. Por eso el bot siempre muestra cómo entendió el mensaje y pide confirmar.
- **Autorización de datos:** el texto es un borrador basado en la Ley 1581 de 2012. Antes de un uso real hay que poner la entidad responsable y su canal de atención y hacerlo revisar.
- **Registro del servidor:** guarda el comienzo de cada mensaje, y el `VERIFY_TOKEN` aparece en la URL de verificación. Cambia el `VERIFY_TOKEN` después de las pruebas o arranca `uvicorn` con `--no-access-log`.
- **Inactividad:** el aviso y el cierre por inactividad los hace el propio servidor; si está apagado, se aplican cuando el usuario vuelve a escribir.
- **Base de datos:** SQLite basta para el prototipo; con varios servidores a la vez se necesitaría PostgreSQL.

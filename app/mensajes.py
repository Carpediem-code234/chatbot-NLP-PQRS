"""Textos del bot en lenguaje sencillo: frases cortas, una idea por mensaje, opciones numeradas.

Los saludos en wayuunaiki ("Jamaya") están atestiguados en el corpus de la Fase 1, pero deben validarse con
hablantes nativos antes de ampliar las respuestas bilingües.

Idiomas: el diálogo no usa estas constantes directamente sino `ACTIVO`, que devuelve el texto en el idioma del
usuario (ver `app/mensajes_wayuu.py`). Si no hay traducción validada para un texto, se usa el español.
"""
import contextvars

_IDIOMA = contextvars.ContextVar("idioma_pqrs", default="es")


def usar_idioma(idioma: str | None):
    """Fija el idioma de los textos para el mensaje que se está atendiendo; devuelve un token para restaurar."""
    return _IDIOMA.set(idioma or "es")


def restaurar_idioma(token):
    _IDIOMA.reset(token)


def idioma_activo() -> str:
    return _IDIOMA.get()


class _TextosActivos:
    """Acceso a los textos en el idioma activo, con el español como respaldo."""

    def __getattr__(self, nombre):
        try:
            valor = globals()[nombre]
        except KeyError:
            raise AttributeError(nombre) from None
        if _IDIOMA.get() == "way":
            from app import mensajes_wayuu
            if mensajes_wayuu.HABILITADO:
                return mensajes_wayuu.TEXTOS.get(nombre, valor)
        return valor


ACTIVO = _TextosActivos()

NOMBRE_TIPO = {"Peticion": "una *petición* (pedir algo)", "Queja": "una *queja* (mal trato o mala atención)",
               "Reclamo": "un *reclamo* (un servicio que no te dieron o te dieron mal)",
               "Sugerencia": "una *sugerencia* (una idea para mejorar)"}

NOMBRE_INTENCION = {
    "solicitar_cita": "pedir una cita", "solicitar_autorizacion": "una autorización",
    "solicitar_documento": "pedir un documento", "solicitar_interprete": "pedir un intérprete o traductor",
    "consultar_estado": "saber cómo va tu trámite", "mal_trato": "mal trato",
    "demora_atencion": "demora en la atención", "infraestructura": "el estado del lugar de atención",
    "medicamento_no_entregado": "un medicamento que no te entregaron", "cita_incumplida": "una cita que no se cumplió",
    "cobro_indebido": "un cobro que no debían hacerte", "servicio_negado": "un servicio que te negaron",
    "mejorar_atencion": "mejorar la atención", "enfoque_intercultural": "la atención a la comunidad wayuu",
}

class ConBotones(str):
    """Texto que por WhatsApp se envía con botones de respuesta (máximo 3, títulos de hasta 20 caracteres).
    El texto ya trae las opciones numeradas, para quien prefiera escribir el número; al tocar un botón,
    WhatsApp devuelve su id, que es ese mismo número."""
    botones: tuple = ()

    def __new__(cls, texto: str, botones):
        obj = super().__new__(cls, texto)
        obj.botones = tuple(botones)
        return obj


def con_botones(texto: str, botones) -> ConBotones:
    return ConBotones(texto, botones)


MENU_PRINCIPAL = ("¿Qué quieres hacer? Toca un botón o escribe el número:\n"
                  "*1* Poner una petición, queja, reclamo o sugerencia 📝\n"
                  "*2* Ver cómo va mi trámite 🔎\n"
                  "*3* Hablar con una persona 👤\n"
                  "También puedes contarme directamente qué pasó. Para anular una solicitud, escribe *anular*.")
BOTONES_MENU = (("1", "📝 Poner una PQRS"), ("2", "🔎 Ver mi trámite"), ("3", "👤 Con una persona"))
BOTONES_SI_NO = (("1", "✅ Sí"), ("2", "❌ No"))
PEDIR_DESCRIPCION = ("Cuéntame con tus palabras qué pasó o qué necesitas ✍️\n"
                     "Por ejemplo: *no me entregaron un medicamento* o *quiero una cita*.")

BIENVENIDA = "¡Hola! 👋 Soy el asistente de *PQRS de salud*.\n" + MENU_PRINCIPAL

# ── Autorización de tratamiento de datos personales (Ley 1581 de 2012 y Decreto 1377 de 2013) ──────────
# ⚠️ Antes de un uso real: poner la entidad responsable y su canal de atención, y hacer revisar estos textos
#    por quien responda legalmente por los datos. Si se cambia el texto, subir la versión: el bot volverá a
#    pedir la autorización a todos.
VERSION_CONSENTIMIENTO = "1.0-2026-11-30"
RESPONSABLE_DATOS = "el equipo del proyecto académico *Chatbot PQRS Salud*"
CANAL_ALTERNO = "la oficina de atención al usuario de tu EPS o IPS"

CONSENTIMIENTO = ("🔒 *Antes de empezar necesito tu permiso.*\n"
                  "Para atender tu solicitud voy a guardar:\n"
                  "• tu número de WhatsApp,\n"
                  "• lo que me escribas (puede tener datos de tu salud),\n"
                  "• tu número de documento, si me lo das.\n"
                  "Los usaremos para registrar tu solicitud, responderte por este chat y, sin tu nombre ni tu "
                  "número, para mejorar este servicio. Contarme datos de salud es *opcional*. "
                  "Puedes retirar el permiso cuando quieras escribiendo *revocar*.\n\n"
                  "¿Aceptas? Toca un botón o escribe el número:\n*1* Acepto ✅\n*2* No acepto ❌\n*3* Leer más 📄")
BOTONES_CONSENTIMIENTO = (("1", "✅ Acepto"), ("2", "❌ No acepto"), ("3", "📄 Leer más"))
BOTONES_ACEPTO_NO = (("1", "✅ Acepto"), ("2", "❌ No acepto"))

CONSENTIMIENTO_COMPLETO = (
    "📄 *Autorización para el tratamiento de datos personales*\n"
    f"*Responsable:* {RESPONSABLE_DATOS}.\n"
    "*Datos:* número de WhatsApp, mensajes de esta conversación, número de documento y la información de "
    "salud que decidas contar, que es un *dato sensible*.\n"
    "*Para qué:* registrar, tramitar y responder tu PQRS; avisarte por este chat cómo va; hacer "
    "estadísticas y mejorar el asistente con datos anonimizados.\n"
    "*Tus derechos (Ley 1581 de 2012):* conocer, actualizar y corregir tus datos, pedir que los borremos "
    f"y retirar este permiso escribiendo *revocar* o en {CANAL_ALTERNO}.\n"
    "*Urgencias:* si escribes una emergencia te diremos que llames al 123, aceptes o no.\n\n"
    "*1* Acepto ✅   *2* No acepto ❌")
CONSENTIMIENTO_REPETIR = "Para seguir necesito tu respuesta 👇"
CONSENTIMIENTO_ACEPTADO = "✅ Gracias. Guardé tu permiso."
CONSENTIMIENTO_RECHAZADO = ("Entendido, no guardaré tus datos 🙏.\n"
                            f"Sin tu permiso no puedo registrar tu solicitud por este chat; puedes hacerla en {CANAL_ALTERNO}.\n"
                            "Si es una emergencia, llama al *123*.\n"
                            "Si cambias de opinión, escribe *acepto*.")
CONSENTIMIENTO_REVOCADO = ("Listo, retiré tu permiso. No guardaré nuevos mensajes tuyos.\n"
                           "Las solicitudes que ya radicaste se seguirán respondiendo, como exige la ley. "
                           f"Si quieres que borremos tus datos, pídelo en {CANAL_ALTERNO}.\n"
                           "Para volver a usar el chat, escribe *acepto*.")
BIENVENIDA_WAY = "¡Jamaya! 👋 " + BIENVENIDA.split("! 👋 ", 1)[1]

MENU = ("Quiero entenderte bien. Tu mensaje es para:\n"
        "*1* Pedir algo 📝\n*2* Poner una queja 😠\n*3* Hacer un reclamo ⚠️\n*4* Dar una sugerencia 💡\n"
        "Responde con el *número*.")

CONFIRMAR = "Entendí que es {tipo}{sobre}.\n¿Es correcto?\n*1* Sí ✅\n*2* No ❌"

PEDIR_DOCUMENTO = ("Para registrar tu solicitud necesito tu *número de documento* (cédula o tarjeta de identidad).\n"
                   "Si no lo tienes, escribe *no tengo*.")
DOCUMENTO_INVALIDO = "No encontré un número de documento. Escríbelo solo con números, o escribe *no tengo*."

RADICADO = ("✅ Listo. Registramos tu {tipo_corto}.\n"
            "Tu número de radicado es:\n*{radicado}*\n"
            "Guárdalo para preguntar cómo va. Te responderemos en máximo *15 días hábiles*.")

PEDIR_RADICADO = "Escríbeme tu número de radicado. Se ve así: *PQRS-20261119-00012*."
RADICADO_NO_ENCONTRADO = "No encontré el radicado *{radicado}*. Revisa el número o escribe *agente*."
ESTADO_RADICADO = {"anulada": "Anulada por ti 🗑️",
                   "radicada": "Recibida, en espera de revisión 📥", "en_tramite": "En trámite 🔄",
                   "respondida": "Respondida ✉️", "cerrada": "Cerrada ✔️"}
INFO_RADICADO = "Tu radicado *{radicado}* ({tipo_corto}):\nEstado: *{estado}*{respuesta}"

URGENCIA = ("⚠️ *Esto puede ser una emergencia.*\nLlama YA al *123* o ve al servicio de urgencias más cercano.\n"
            "Este chat no atiende emergencias.")
AGENTE = ("👤 Le avisé a un funcionario. Te escribirá por este chat en horario de atención "
          "(lunes a viernes, 7 a. m. a 5 p. m.).")
SIN_CONTENIDO = "No entendí tu mensaje 🤔. ¿Me cuentas con palabras qué necesitas?"
AUDIO = ("🎙️ Todavía no puedo escuchar notas de voz.\n"
         "Escríbeme con palabras sencillas, o escribe *agente* para hablar con una persona.")
NO_TEXTO = "Por ahora solo entiendo mensajes de texto. ¿Me cuentas con palabras qué necesitas?"
AGRADECIMIENTO = "¡Con gusto! 😊 Si necesitas algo más, escríbeme."
FUERA_DE_ALCANCE = ("Solo puedo ayudarte con *peticiones, quejas, reclamos y sugerencias de salud*.\n"
                    "¿Tienes alguna? Cuéntame.")
CANCELADO = "Listo, cancelé lo que estábamos haciendo. Cuando quieras, cuéntame qué necesitas."

# ── Cierre de la conversación ────────────────────────────────────────────────────────────────────
ALGO_MAS = "¿Necesitas algo más? Toca un botón o escribe el número:\n*1* Sí, otra cosa 👍\n*2* No, terminar 👋"
BOTONES_ALGO_MAS = (("1", "👍 Sí, otra cosa"), ("2", "👋 No, terminar"))
DESPEDIDA = "¡Gracias por escribirnos! 👋 Terminé la conversación. Si necesitas algo más, escribe *hola*."
DESPEDIDA_SIN_RADICAR = ("Listo, terminé la conversación. Tu solicitud *no quedó registrada*.\n"
                         "¡Gracias por escribirnos! 👋 Si necesitas algo, escribe *hola*.")
DESPEDIDA_RADICADO = ("Antes de irte registré tu {tipo_corto} sin número de documento.\n"
                      "Tu número de radicado es:\n*{radicado}*\n"
                      "Guárdalo para preguntar cómo va. ¡Gracias por escribirnos! 👋")
# ── Anular una PQRS radicada (desistimiento: queda en el historial como anulada) ─────────────────────
ANULAR_CUAL = "¿Cuál solicitud quieres anular? Toca un botón o escribe el número:\n{opciones}"
ANULAR_CUAL_ESCRIBIR = ("Tienes varias solicitudes abiertas. Escríbeme el número de radicado de la que quieres "
                        "anular. Se ve así: *PQRS-20261119-00012*.")
ANULAR_CONFIRMAR = ("¿Seguro que quieres anular tu {tipo_corto} *{radicado}*? Ya no la tramitaremos.\n"
                    "*1* Sí, anular ✅\n*2* No ❌")
BOTONES_ANULAR = (("1", "✅ Sí, anular"), ("2", "❌ No"))
ANULADA = ("Listo, anulé tu {tipo_corto} *{radicado}* 🗑️.\n"
           "Queda en el historial como anulada. Si lo necesitas, puedes presentarla otra vez.")
ANULAR_NO = "Está bien, no anulé nada. Tu solicitud sigue su trámite."
SIN_PQRS_ANULABLES = ("No encontré solicitudes tuyas que se puedan anular. "
                      "Solo se pueden anular las que todavía no han sido respondidas.")
NO_ANULABLE = "La solicitud *{radicado}* ya está *{estado}* y no se puede anular."

TRADUCCION = "🌐 Traduje tu mensaje del wayuunaiki así: «{traduccion}»"

SEGUIMOS = "👋 ¡Hola de nuevo! Seguimos con tu solicitud. Si prefieres empezar de nuevo, escribe *cancelar*."
PEDIR_MAS_DETALLE = ("Cuéntame un poco más, con tus palabras: ¿qué pasó o qué necesitas? ✍️\n"
                     "Si prefieres terminar, escribe *chao*.")
AVISO_INACTIVIDAD = ("⏰ ¿Sigues ahí? Tu solicitud todavía no está registrada.\n"
                     "Si no respondes en {minutos} minutos cerraré la conversación.")
CIERRE_SIN_RADICAR = ("⏰ Cerré la conversación porque no recibí respuesta. Tu solicitud *no quedó registrada*.\n"
                      "Cuando quieras, escribe *hola* para empezar de nuevo.")
CIERRE_RADICADO = ("⏰ Como no recibí respuesta, registré tu {tipo_corto} sin número de documento.\n"
                   "Tu número de radicado es:\n*{radicado}*\n"
                   "Guárdalo para preguntar cómo va. Si necesitas algo más, escribe *hola*.")

# ── Idioma (solo se ofrece si app/mensajes_wayuu.py está habilitado) ─────────────────────────────────
IDIOMA = "🌐 ¿En qué idioma quieres que te atienda? Toca un botón o escribe el número:\n*1* Español\n*2* Wayuunaiki"
BOTONES_IDIOMA = (("1", "Español"), ("2", "Wayuunaiki"))
IDIOMA_ELEGIDO = "✅ Listo, te atenderé en español."
OPCION_INVALIDA = "Responde solo con el número de la opción, o escribe *cancelar*."

TIPO_CORTO = {"Peticion": "petición", "Queja": "queja", "Reclamo": "reclamo", "Sugerencia": "sugerencia"}

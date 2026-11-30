"""Textos del bot en wayuunaiki.

⚠️ VACÍO A PROPÓSITO. Estos textos los deben escribir y validar hablantes nativos de wayuunaiki, idealmente con
experiencia en salud. No se deben llenar con traducción automática ni con un modelo de lenguaje: un mensaje mal
traducido sobre una urgencia o sobre el permiso de datos puede confundir o perjudicar al usuario.

Cómo llenarlo:
  1. Para cada clave de CLAVES_MINIMAS, copiar el texto en español de `app/mensajes.py` y escribir su traducción.
  2. Mantener tal cual los marcadores entre llaves ({tipo}, {sobre}, {radicado}, {tipo_corto}, {minutos}, {estado},
     {respuesta}), el formato *negrita* y los números de las opciones (*1*, *2*, ...).
  3. Los botones son tuplas (id, título): no cambiar el id; el título debe tener 20 caracteres o menos.
  4. Los diccionarios (NOMBRE_TIPO, TIPO_CORTO, NOMBRE_INTENCION, ESTADO_RADICADO) se traducen completos.
  5. VERSION_CONSENTIMIENTO debe ser distinta de la española (por ejemplo "1.0-way-AAAA-MM-DD"): el permiso se
     pide y se registra en el idioma en que el usuario lo leyó.
  6. Escribir en VALIDADO_POR quién validó y cuándo, y entonces poner HABILITADO = True.
     `python -m pytest tests/test_menu_y_consentimiento.py` comprueba que no falte nada.

Mientras HABILITADO sea False, el bot no ofrece el wayuunaiki y funciona solo en español.
"""

HABILITADO = False
VALIDADO_POR = ""        # p. ej. "Nombre Apellido (hablante nativo, facilitador intercultural de la IPS), 2026-12-05"

TEXTOS: dict = {
    # "BIENVENIDA": "...",
}

# Textos necesarios para que toda la conversación (permiso, menú, trámite, cierre) quede en wayuunaiki
CLAVES_MINIMAS = [
    "IDIOMA", "IDIOMA_ELEGIDO", "BOTONES_IDIOMA",
    "VERSION_CONSENTIMIENTO", "CONSENTIMIENTO", "BOTONES_CONSENTIMIENTO", "CONSENTIMIENTO_COMPLETO",
    "BOTONES_ACEPTO_NO", "CONSENTIMIENTO_REPETIR", "CONSENTIMIENTO_ACEPTADO", "CONSENTIMIENTO_RECHAZADO",
    "CONSENTIMIENTO_REVOCADO",
    "BIENVENIDA", "BIENVENIDA_WAY", "MENU_PRINCIPAL", "BOTONES_MENU", "PEDIR_DESCRIPCION",
    "MENU", "CONFIRMAR", "BOTONES_SI_NO", "NOMBRE_TIPO", "NOMBRE_INTENCION", "TIPO_CORTO",
    "PEDIR_DOCUMENTO", "DOCUMENTO_INVALIDO", "RADICADO", "PEDIR_RADICADO", "RADICADO_NO_ENCONTRADO",
    "INFO_RADICADO", "ESTADO_RADICADO",
    "URGENCIA", "AGENTE", "SIN_CONTENIDO", "AUDIO", "NO_TEXTO", "AGRADECIMIENTO", "FUERA_DE_ALCANCE",
    "CANCELADO", "OPCION_INVALIDA",
    "ALGO_MAS", "BOTONES_ALGO_MAS", "DESPEDIDA", "DESPEDIDA_SIN_RADICAR", "DESPEDIDA_RADICADO", "PEDIR_MAS_DETALLE", "SEGUIMOS", "TRADUCCION",
    "ANULAR_CUAL", "ANULAR_CUAL_ESCRIBIR", "ANULAR_CONFIRMAR", "BOTONES_ANULAR", "ANULADA", "ANULAR_NO",
    "SIN_PQRS_ANULABLES", "NO_ANULABLE",
    "AVISO_INACTIVIDAD", "CIERRE_SIN_RADICAR", "CIERRE_RADICADO",
]


def faltantes() -> list[str]:
    """Claves que todavía no tienen traducción."""
    return [k for k in CLAVES_MINIMAS if k not in TEXTOS]

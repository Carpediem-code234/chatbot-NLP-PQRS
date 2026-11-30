"""Cierre de conversaciones inactivas.

Si el usuario deja un trámite a medias:
  • a los MINUTOS_AVISO se le pregunta si sigue ahí (una sola vez);
  • a los MINUTOS_SESION se cierra la conversación. Si ya había confirmado el tipo de PQRS (estado
    pidiendo_documento), se radica sin documento y se le envía el número; si no, se le avisa que no quedó
    registrada. Fuera de un trámite (menú, «¿algo más?», permiso pendiente) se cierra sin escribirle; si había
    un mensaje guardado a la espera del permiso de datos, se borra.

`cerrar_conversacion` la usan el vigilante periódico (app/main.py) y el diálogo, por si el usuario vuelve a
escribir antes de que el vigilante pase.
"""
import logging

from app import mensajes

M = mensajes.ACTIVO
log = logging.getLogger("pqrs-bot")
TRAMITE = {"describiendo", "confirmando", "eligiendo_tipo", "pidiendo_documento"}


def cerrar_conversacion(db, telefono: str, estado: str, datos: dict) -> str | None:
    """Cierra una conversación vencida y devuelve el mensaje para el usuario (None si no hay que escribirle)."""
    texto = None
    if estado == "pidiendo_documento" and datos.get("tipo") and datos.get("descripcion"):
        radicado = db.radicar(telefono, datos["tipo"], datos.get("intencion"), datos["descripcion"], None,
                              datos.get("confianza"), datos.get("origen", "modelo"), datos.get("traduccion"))
        db.registrar_evento(telefono, "cierre_inactividad", f"radicado {radicado}")
        texto = M.CIERRE_RADICADO.format(tipo_corto=M.TIPO_CORTO[datos["tipo"]], radicado=radicado)
    elif estado in TRAMITE:
        db.registrar_evento(telefono, "cierre_inactividad", f"sin radicar ({estado})")
        texto = M.CIERRE_SIN_RADICAR
    db.guardar_conversacion(telefono, "inicio")
    return texto


async def revisar_inactivas(db, wa, minutos_aviso: int, minutos_cierre: int) -> list[tuple[str, str]]:
    """Avisa o cierra las conversaciones inactivas. Devuelve [(teléfono, acción)]."""
    acciones = []
    for tel, estado, datos, minutos in db.conversaciones_inactivas(min(minutos_aviso, minutos_cierre)):
        token = mensajes.usar_idioma(db.idioma(tel))
        try:
            if minutos >= minutos_cierre:
                texto = cerrar_conversacion(db, tel, estado, datos)
                accion = "radicado" if texto and "PQRS-" in texto else "cerrado" if texto else "cerrado_en_silencio"
            elif estado in TRAMITE and minutos_aviso < minutos_cierre and not datos.get("avisado"):
                texto = M.AVISO_INACTIVIDAD.format(minutos=minutos_cierre - minutos_aviso)
                db.marcar_avisado(tel)
                accion = "aviso"
            else:
                continue
            if texto:
                await wa.enviar_texto(tel, texto)
            acciones.append((tel, accion))
        finally:
            mensajes.restaurar_idioma(token)
    if acciones:
        log.info("inactividad: %s", [(t[-4:].rjust(10, "*"), a) for t, a in acciones])
    return acciones

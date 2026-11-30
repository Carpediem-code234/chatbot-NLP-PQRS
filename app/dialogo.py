"""Lógica de conversación del chatbot (independiente de WhatsApp, para poder probarla y simularla).

Estados de una conversación:
    eligiendo_idioma  → (solo si el wayuunaiki está habilitado) 1 español · 2 wayuunaiki
    consentimiento    → se pidió la autorización de tratamiento de datos (1 acepto · 2 no acepto · 3 leer más)
    inicio            → espera un mensaje nuevo
    menu_principal    → tras el saludo: 1 poner una PQRS · 2 ver mi trámite · 3 hablar con una persona (con botones)
    describiendo      → el usuario eligió poner una PQRS y se le pidió que cuente qué pasó
    confirmando       → el modelo propuso un tipo de PQRS con confianza ≥ τ; se pide confirmar (1 Sí / 2 No)
    eligiendo_tipo    → confianza < τ o el usuario dijo que no: menú 1-4 (regla R2)
    pidiendo_documento→ se pide el documento para radicar
    pidiendo_radicado → el usuario quiere saber cómo va su trámite
    algo_mas          → terminó un trámite: 1 otra cosa (menú) · 2 terminar (despedida)
    eligiendo_anulacion / confirmando_anulacion → el usuario quiere anular (desistir de) una PQRS ya radicada

Si el usuario deja un trámite a medias, la conversación se cierra por inactividad (app/inactividad.py).

En CUALQUIER estado se revisa primero la regla de urgencia (→ 123), aun sin autorización: la Ley 1581 exceptúa
las urgencias médicas. Después, si el usuario no ha aceptado el tratamiento de sus datos, se le pide; mientras no
acepte no se guarda nada de lo que escribe. Luego van la regla de agente y las palabras para cancelar.
"""
import logging
import re

import joblib
import pandas as pd

from app import mensajes, mensajes_wayuu
from app.almacen import ANULABLES, Almacen
from app.formulario_admin import FormularioAdmin
from app.inactividad import cerrar_conversacion
from app.traductor_wayuu import es_wayuunaiki, traduccion_util
from app.reentrenamiento import Reentrenador
from app.seguridad import revisar
from src.preprocesamiento import cargar_way2esp, normalizar, preparar

log = logging.getLogger("pqrs-bot")
M = mensajes.ACTIVO                # textos en el idioma del usuario (español si no hay traducción validada)

INTENCION_TIPO = {
    "solicitar_cita": "Peticion", "solicitar_autorizacion": "Peticion", "solicitar_documento": "Peticion",
    "solicitar_interprete": "Peticion", "consultar_estado": "Peticion",
    "mal_trato": "Queja", "demora_atencion": "Queja", "infraestructura": "Queja",
    "medicamento_no_entregado": "Reclamo", "cita_incumplida": "Reclamo", "cobro_indebido": "Reclamo",
    "servicio_negado": "Reclamo", "mejorar_atencion": "Sugerencia", "enfoque_intercultural": "Sugerencia",
}
OPCIONES_MENU = {"1": "Peticion", "2": "Queja", "3": "Reclamo", "4": "Sugerencia"}
OPCIONES_PRINCIPAL = {"1": "pqrs", "2": "estado", "3": "agente"}
PALABRAS_PRINCIPAL = {"pqrs": "pqrs", "poner": "pqrs", "radicar": "pqrs", "queja": "pqrs", "reclamo": "pqrs",
                      "peticion": "pqrs", "sugerencia": "pqrs", "tramite": "estado", "estado": "estado",
                      "radicado": "estado", "consultar": "estado", "persona": "agente", "alguien": "agente",
                      "funcionario": "agente"}
PALABRAS_MENU = {"pedir": "Peticion", "peticion": "Peticion", "queja": "Queja", "reclamo": "Reclamo",
                 "sugerencia": "Sugerencia", "idea": "Sugerencia"}
SI = {"1", "si", "aa", "ok", "okey", "correcto", "claro", "dale", "listo", "eso", "exacto", "asi es"}
NO = {"2", "no", "nop", "incorrecto", "falso", "esta mal"}
CANCELAR = {"cancelar", "salir", "reiniciar", "menu", "0", "empezar de nuevo"}
ACEPTA = {"1", "acepto", "si acepto", "si", "aa", "de acuerdo", "estoy de acuerdo", "autorizo"}
RECHAZA = {"2", "no", "no acepto", "nnojo", "no autorizo"}
LEER = {"3", "leer", "leer mas", "mas", "ver mas", "mas informacion"}
REVOCAR = {"revocar", "revoco", "retirar permiso", "revocar permiso", "borrar mis datos"}
OTRA_COSA = {"1", "si", "aa", "otra", "otra cosa", "si otra cosa", "si por favor"}
TERMINAR = {"2", "no", "nnojo", "terminar", "no terminar", "no gracias", "gracias", "muchas gracias", "chao", "chau",
            "adios", "hasta luego", "eso es todo", "nada mas", "finalizar", "listo gracias"}
FRASES_FIN = {"terminar", "finalizar", "chao", "chau", "adios", "bye", "hasta luego", "hasta pronto", "nos vemos",
              "eso es todo", "nada mas", "me voy", "ya me voy"}
PALABRAS_FIN = {"chao", "chau", "adios", "bye"}         # "gracias, chao", "ok adiós"...
ANULAR = {"anular", "anula", "anulo", "anulen", "eliminar", "elimina", "elimino", "eliminen", "desistir", "desisto"}
NO_ES_UNA_PQRS = {"cita", "citas", "examen", "examenes", "orden", "cirugia", "consulta", "autorizacion", "turno"}
SALUDOS = {"hola", "ola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "hola buenas", "hola buenos dias",
           "hola buenas tardes", "hola buenas noches", "jamaya", "jamayaa", "hi", "hello", "hey"}
CAMBIAR_IDIOMA = {"idioma", "cambiar idioma", "wayuunaiki", "language"}
IDIOMAS = {"1": "es", "espanol": "es", "2": "way", "wayuunaiki": "way", "wayuu": "way"}
RADICADO_RE = re.compile(r"pqrs\W*(\d{8})\W*(\d{1,5})", re.I)


class Modelo:
    """Envuelve el modelo M3 entrenado en la Fase 2 (models/modelo_pqrs_m3.joblib)."""

    def __init__(self, ruta):
        art = joblib.load(ruta)
        self.m_tipo, self.m_int, self.tau = art["tipo"], art["intencion"], float(art["tau"])

    def predecir(self, texto: str) -> dict:
        fila = preparar(pd.DataFrame({"texto": [texto]}))
        p = self.m_tipo.predict_proba(fila)[0]
        return {"tipo": str(self.m_tipo.classes_[p.argmax()]), "confianza": float(p.max()),
                "intencion": str(self.m_int.predict(fila)[0]),
                "probabilidades": {str(c): round(float(v), 3) for c, v in zip(self.m_tipo.classes_, p)}}


def _tiene_way(texto: str) -> bool:
    way = cargar_way2esp()
    return any(w.strip(".,!?¡¿'").lower() in way or w.lower().startswith("jamaya") for w in texto.split())


TRAMITE_PREGUNTA = {"describiendo", "confirmando", "eligiendo_tipo", "pidiendo_documento", "pidiendo_radicado"}
TRAMITE_SIN_RADICAR = {"describiendo", "confirmando", "eligiendo_tipo", "pidiendo_documento"}


def _radicado(m) -> str:
    return f"PQRS-{m.group(1)}-{int(m.group(2)):05d}"


def _es_anulacion(norm: str, texto: str) -> bool:
    """"Eliminar", "anular PQRS-...", "quiero desistir": sí. "me eliminaron la cita": no."""
    palabras = norm.split()
    if RADICADO_RE.search(texto):
        return any(p in ANULAR for p in palabras)
    return (any(p in ANULAR for p in palabras) and len(palabras) <= 6
            and not any(p in NO_ES_UNA_PQRS for p in palabras))      # "anular mi cita" es otra cosa


def _es_despedida(norm: str) -> bool:
    palabras = norm.split()
    return norm in FRASES_FIN or (0 < len(palabras) <= 4 and any(p in PALABRAS_FIN for p in palabras))


def _primera_palabra(norm: str) -> str:
    return norm.split()[0] if norm.split() else ""


class Dialogo:
    def __init__(self, almacen: Almacen, modelo: Modelo, minutos_sesion: int = 30, admins=frozenset(),
                 modelo_path=None, notificar=None, exigir_consentimiento: bool = True, traductor=None):
        self.db, self.modelo, self.minutos = almacen, modelo, minutos_sesion
        self.traductor = traductor                     # app/traductor_wayuu.py (opcional): None = solo glosario
        self.exigir_consentimiento = exigir_consentimiento
        self.formulario = FormularioAdmin(almacen, set(admins))
        # Reentrenamiento automático tras cada #nuevo (solo si se indica dónde está el modelo y cómo avisar)
        self.modelo_path, self.notificar = modelo_path, notificar
        if modelo_path and notificar:
            self.reentrenador = Reentrenador(self._fin_reentreno)
            self.formulario.al_guardar = self._pedir_reentreno

    def _pedir_reentreno(self, tel):
        if self.reentrenador.lanzar(tel):
            return "⏳ Reentrenando el modelo con el nuevo dato (1–2 min). Te aviso al terminar."
        return "⏳ Ya hay un reentrenamiento en curso; al terminar se hará otro que incluye este dato."

    def _fin_reentreno(self, tel, ok, resumen):
        if ok:
            self.modelo = Modelo(self.modelo_path)                 # recarga en caliente, sin reiniciar
            self.notificar(tel, f"✅ *Modelo actualizado*\n{resumen}")
        else:
            self.notificar(tel, f"⚠️ El reentrenamiento falló; sigo con el modelo anterior.\n{resumen}")

    # ── punto de entrada ─────────────────────────────────────────────────────────
    def responder(self, telefono: str, texto: str) -> list[str]:
        """Fija el idioma del usuario y, si su conversación anterior quedó a medias y venció, la cierra primero
        (radicando lo que ya había confirmado) antes de atender el mensaje nuevo."""
        idioma = self.db.idioma(telefono) if mensajes_wayuu.HABILITADO else None
        token = mensajes.usar_idioma(idioma)
        try:
            previos = []
            vencida = self.db.conversacion_vencida(telefono, self.minutos)
            if vencida:
                aviso = cerrar_conversacion(self.db, telefono, *vencida)
                if aviso:
                    previos.append(aviso)
            return previos + self._responder(telefono, texto)
        finally:
            mensajes.restaurar_idioma(token)

    def _responder(self, telefono: str, texto: str) -> list[str]:
        estado, datos = self.db.leer_conversacion(telefono, self.minutos)
        if self.formulario.activa(telefono, texto, estado):      # #nuevo (solo administradores)
            return self.formulario.responder(telefono, texto, estado, datos)
        norm = normalizar(texto)

        # Un mensaje en wayuunaiki se traduce UNA vez aquí: las reglas de seguridad (escritas en español) se revisan
        # también sobre la traducción, para no perder una urgencia escrita en wayuunaiki.
        self._traduccion = self._traducir(texto) if estado in ("inicio", "menu_principal", "describiendo",
                                                                "algo_mas", "consentimiento") else None
        regla = revisar(texto) or (revisar(self._traduccion) if self._traduccion else None)
        con_permiso = (not self.exigir_consentimiento
                       or self.db.consentimiento_vigente(telefono, M.VERSION_CONSENTIMIENTO))
        if regla == "urgencia":                       # siempre, con o sin autorización
            self.db.registrar_evento(telefono, "urgencia", texto if con_permiso else None)
            return [M.URGENCIA]                       # no cambia el estado: puede seguir después
        if mensajes_wayuu.HABILITADO:                 # el idioma se elige antes del permiso: debe entenderlo
            if estado == "eligiendo_idioma":
                if _es_despedida(norm):
                    self.db.guardar_conversacion(telefono, "inicio")      # se borra el mensaje pendiente
                    return [M.DESPEDIDA]
                return self._eligiendo_idioma(telefono, texto, norm, datos)
            if norm in CAMBIAR_IDIOMA or (self.db.idioma(telefono) is None and _tiene_way(texto)):
                pendiente = None if norm in CAMBIAR_IDIOMA else texto
                self.db.guardar_conversacion(telefono, "eligiendo_idioma", {"pendiente": pendiente} if pendiente else {})
                return [self._pregunta_idioma()]
        if not con_permiso:
            if _es_despedida(norm):                   # se va sin decidir: no se registra nada y se borra lo pendiente
                self.db.guardar_conversacion(telefono, "inicio")
                return [M.DESPEDIDA]
            return self._consentimiento(telefono, texto, norm, estado, datos)
        if norm in REVOCAR:
            self.db.registrar_consentimiento(telefono, "revoca", M.VERSION_CONSENTIMIENTO)
            self.db.guardar_conversacion(telefono, "consentimiento")
            return [M.CONSENTIMIENTO_REVOCADO]
        if regla == "agente":
            self.db.registrar_evento(telefono, "agente", texto)
            return [M.AGENTE, self._preguntar_algo_mas(telefono)]
        if _es_despedida(norm):                       # en cualquier paso del trámite
            return self._despedirse(telefono, estado, datos)
        if _es_anulacion(norm, texto) and estado not in ("eligiendo_anulacion", "confirmando_anulacion"):
            if estado in TRAMITE_SIN_RADICAR and not RADICADO_RE.search(texto):
                self.db.guardar_conversacion(telefono, "inicio")      # lo que anula es el trámite en curso
                return [M.CANCELADO]
            return self._anular(telefono, texto)
        if norm in SALUDOS and estado != "inicio":     # vuelve a saludar a mitad de algo: se retoma
            return self._saludo_a_mitad(telefono, texto, estado, datos)
        if norm in CANCELAR and estado != "inicio":
            self.db.guardar_conversacion(telefono, "inicio")
            return [M.CANCELADO]

        manejador = {"menu_principal": self._menu_principal, "describiendo": self._describiendo,
                     "confirmando": self._confirmando, "eligiendo_tipo": self._eligiendo_tipo,
                     "pidiendo_documento": self._pidiendo_documento,
                     "pidiendo_radicado": self._pidiendo_radicado,
                     "algo_mas": self._algo_mas, "eligiendo_anulacion": self._eligiendo_anulacion,
                     "confirmando_anulacion": self._confirmando_anulacion}.get(estado, self._inicio)
        return manejador(telefono, texto, norm, datos)

    # ── estados ──────────────────────────────────────────────────────────────────
    def _pregunta_idioma(self):
        """La pregunta se muestra en español y, si ya está traducida, también en wayuunaiki."""
        texto = mensajes.IDIOMA
        if "IDIOMA" in mensajes_wayuu.TEXTOS:
            texto += "\n\n" + mensajes_wayuu.TEXTOS["IDIOMA"]
        return M.con_botones(texto, mensajes.BOTONES_IDIOMA)

    def _eligiendo_idioma(self, tel, texto, norm, datos):
        idioma = IDIOMAS.get(norm)
        if not idioma:
            return [mensajes.OPCION_INVALIDA, self._pregunta_idioma()]
        self.db.guardar_idioma(tel, idioma)
        mensajes.usar_idioma(idioma)                  # el resto de la respuesta ya sale en el idioma elegido
        self.db.guardar_conversacion(tel, "inicio")
        pendiente = datos.get("pendiente")
        if pendiente:
            return [M.IDIOMA_ELEGIDO] + self._responder(tel, pendiente)
        if self.exigir_consentimiento and not self.db.consentimiento_vigente(tel, M.VERSION_CONSENTIMIENTO):
            return [M.IDIOMA_ELEGIDO] + self._consentimiento(tel, "", "", "inicio", {})
        self.db.guardar_conversacion(tel, "menu_principal")
        return [M.IDIOMA_ELEGIDO, M.con_botones(M.MENU_PRINCIPAL, M.BOTONES_MENU)]

    def _consentimiento(self, tel, texto, norm, estado, datos):
        """Pide la autorización de tratamiento de datos antes de guardar nada de la conversación. El primer
        mensaje se conserva en la sesión y se atiende al aceptar; si el usuario no acepta, se descarta."""
        if estado == "consentimiento":
            if norm in ACEPTA:
                self.db.registrar_consentimiento(tel, "acepta", M.VERSION_CONSENTIMIENTO)
                self.db.guardar_conversacion(tel, "inicio")
                pendiente = datos.get("pendiente")
                if pendiente:                          # se atiende lo que escribió antes de aceptar
                    return [M.CONSENTIMIENTO_ACEPTADO] + self._responder(tel, pendiente)
                self.db.guardar_conversacion(tel, "menu_principal")
                return [M.CONSENTIMIENTO_ACEPTADO, M.con_botones(M.MENU_PRINCIPAL, M.BOTONES_MENU)]
            if norm in RECHAZA or (len(norm.split()) <= 3 and _primera_palabra(norm) == "no"):
                self.db.registrar_consentimiento(tel, "rechaza", M.VERSION_CONSENTIMIENTO)
                self.db.guardar_conversacion(tel, "consentimiento")       # se descarta el mensaje pendiente
                return [M.CONSENTIMIENTO_RECHAZADO]
            if norm in LEER:
                return [M.con_botones(M.CONSENTIMIENTO_COMPLETO, M.BOTONES_ACEPTO_NO)]
            if not datos.get("pendiente") and len(norm.split()) >= 2:
                self.db.guardar_conversacion(tel, "consentimiento", {"pendiente": texto})
            return [M.CONSENTIMIENTO_REPETIR, M.con_botones(M.CONSENTIMIENTO, M.BOTONES_CONSENTIMIENTO)]
        pendiente = texto if norm and norm not in ACEPTA else None
        self.db.guardar_conversacion(tel, "consentimiento", {"pendiente": pendiente} if pendiente else {})
        return [M.con_botones(M.CONSENTIMIENTO, M.BOTONES_CONSENTIMIENTO)]

    def _despedirse(self, tel, estado, datos):
        """El usuario se despide. Como en el cierre por inactividad: si ya confirmó el tipo, se radica sin
        documento; si el trámite iba antes de eso, se le dice que no quedó registrado."""
        self.db.guardar_conversacion(tel, "inicio")
        if estado == "pidiendo_documento" and datos.get("tipo") and datos.get("descripcion"):
            radicado = self.db.radicar(tel, datos["tipo"], datos.get("intencion"), datos["descripcion"], None,
                                       datos.get("confianza"), datos.get("origen", "modelo"), datos.get("traduccion"))
            return [M.DESPEDIDA_RADICADO.format(tipo_corto=M.TIPO_CORTO[datos["tipo"]], radicado=radicado)]
        if estado in ("describiendo", "confirmando", "eligiendo_tipo"):
            return [M.DESPEDIDA_SIN_RADICAR]
        return [M.DESPEDIDA]

    def _saludo_a_mitad(self, tel, texto, estado, datos):
        """Saluda y repite la pregunta pendiente (o muestra el menú si no había nada pendiente)."""
        if estado in TRAMITE_PREGUNTA:
            self.db.guardar_conversacion(tel, estado, datos)          # está activo: se reinicia el reloj
            return [M.SEGUIMOS, self._pregunta_pendiente(estado, datos)]
        self.db.guardar_conversacion(tel, "menu_principal")
        return [M.con_botones(M.BIENVENIDA_WAY if _tiene_way(texto) else M.BIENVENIDA, M.BOTONES_MENU)]

    def _pregunta_pendiente(self, estado, datos):
        if estado == "confirmando":
            return self._texto_confirmar(datos["tipo"], datos.get("intencion"))
        return {"describiendo": M.PEDIR_DESCRIPCION, "eligiendo_tipo": M.MENU,
                "pidiendo_documento": M.PEDIR_DOCUMENTO, "pidiendo_radicado": M.PEDIR_RADICADO}[estado]

    @staticmethod
    def _texto_confirmar(tipo, intencion):
        sobre = f", sobre *{M.NOMBRE_INTENCION[intencion]}*" if intencion in M.NOMBRE_INTENCION else ""
        return M.con_botones(M.CONFIRMAR.format(tipo=M.NOMBRE_TIPO[tipo], sobre=sobre), M.BOTONES_SI_NO)

    # ── anular una PQRS radicada ─────────────────────────────────────────────────
    def _anular(self, tel, texto):
        m = RADICADO_RE.search(texto)
        if m:
            return self._confirmar_anulacion(tel, _radicado(m))
        abiertas = self.db.pqrs_anulables(tel)
        if not abiertas:
            self.db.guardar_conversacion(tel, "inicio")
            return [M.SIN_PQRS_ANULABLES]
        if len(abiertas) == 1:
            return self._confirmar_anulacion(tel, abiertas[0]["radicado"])
        if len(abiertas) > 3:                          # WhatsApp admite 3 botones: que escriba el radicado
            self.db.guardar_conversacion(tel, "eligiendo_anulacion", {"opciones": []})
            return [M.ANULAR_CUAL_ESCRIBIR]
        opciones = [p["radicado"] for p in abiertas]
        lineas = "\n".join(f"*{i}* {p['radicado']} ({M.TIPO_CORTO[p['tipo']]})" for i, p in enumerate(abiertas, 1))
        self.db.guardar_conversacion(tel, "eligiendo_anulacion", {"opciones": opciones})
        return [M.con_botones(M.ANULAR_CUAL.format(opciones=lineas),
                              [(str(i), r) for i, r in enumerate(opciones, 1)])]

    def _eligiendo_anulacion(self, tel, texto, norm, datos):
        opciones = datos.get("opciones", [])
        m = RADICADO_RE.search(texto)
        if m:
            return self._confirmar_anulacion(tel, _radicado(m))
        if norm.isdigit() and 1 <= int(norm) <= len(opciones):
            return self._confirmar_anulacion(tel, opciones[int(norm) - 1])
        repetir = M.OPCION_INVALIDA if opciones else M.ANULAR_CUAL_ESCRIBIR
        return self._mensaje_nuevo_o_repetir(tel, texto, norm, datos, repetir)

    def _confirmar_anulacion(self, tel, radicado):
        r = self.db.buscar(radicado)
        if not r or r["telefono"] != tel:              # solo el dueño puede anular su radicado
            self.db.guardar_conversacion(tel, "inicio")
            return [M.RADICADO_NO_ENCONTRADO.format(radicado=radicado)]
        if r["estado"] not in ANULABLES:
            self.db.guardar_conversacion(tel, "inicio")
            return [M.NO_ANULABLE.format(radicado=radicado, estado=M.ESTADO_RADICADO[r["estado"]])]
        self.db.guardar_conversacion(tel, "confirmando_anulacion", {"radicado": radicado, "tipo": r["tipo"]})
        return [M.con_botones(M.ANULAR_CONFIRMAR.format(tipo_corto=M.TIPO_CORTO[r["tipo"]], radicado=radicado),
                              M.BOTONES_ANULAR)]

    def _confirmando_anulacion(self, tel, texto, norm, datos):
        if norm in SI or _primera_palabra(norm) in {"si", "aa"}:
            self.db.actualizar(datos["radicado"], estado="anulada")
            self.db.registrar_evento(tel, "anulacion", datos["radicado"])
            return [M.ANULADA.format(tipo_corto=M.TIPO_CORTO[datos["tipo"]], radicado=datos["radicado"]),
                    self._preguntar_algo_mas(tel)]
        if norm in NO or _primera_palabra(norm) == "no":
            return [M.ANULAR_NO, self._preguntar_algo_mas(tel)]
        return self._mensaje_nuevo_o_repetir(tel, texto, norm, datos, M.OPCION_INVALIDA)

    def _preguntar_algo_mas(self, tel):
        self.db.guardar_conversacion(tel, "algo_mas")
        return M.con_botones(M.ALGO_MAS, M.BOTONES_ALGO_MAS)

    def _algo_mas(self, tel, texto, norm, datos):
        if norm in OTRA_COSA:
            self.db.guardar_conversacion(tel, "menu_principal")
            return [M.con_botones(M.MENU_PRINCIPAL, M.BOTONES_MENU)]
        if norm in TERMINAR:
            self.db.guardar_conversacion(tel, "inicio")
            return [M.DESPEDIDA]
        if len(norm.split()) >= 2:                     # escribió algo nuevo: se atiende como mensaje nuevo
            self.db.guardar_conversacion(tel, "inicio")
            return self._inicio(tel, texto, norm, {})
        return [M.con_botones(M.OPCION_INVALIDA + "\n\n" + M.ALGO_MAS, M.BOTONES_ALGO_MAS)]

    def _traducir(self, texto):
        """Traducción al español si el mensaje está en wayuunaiki y hay traductor; None en otro caso."""
        if self.traductor is None or not es_wayuunaiki(texto):
            return None
        try:
            traduccion = self.traductor.a_espanol(texto)
            if not traduccion_util(traduccion):
                log.warning("Traducción descartada por degenerada: %r", traduccion[:80])
                return None
            log.info("traducción wayuunaiki → español: %r", traduccion[:80])
            return traduccion
        except Exception:
            log.exception("Falló el traductor; se sigue con el glosario")
            return None

    def _menu_principal(self, tel, texto, norm, datos):
        palabras = norm.split()
        opcion = OPCIONES_PRINCIPAL.get(norm)
        if not opcion and len(palabras) <= 4:          # "quiero poner una queja" sí; una queja ya contada, no
            opcion = next((o for p, o in PALABRAS_PRINCIPAL.items() if p in palabras), None)
        if opcion == "pqrs":
            self.db.guardar_conversacion(tel, "describiendo")
            return [M.PEDIR_DESCRIPCION]
        if opcion == "estado":
            self.db.guardar_conversacion(tel, "pidiendo_radicado")
            return [M.PEDIR_RADICADO]
        if opcion == "agente":
            self.db.registrar_evento(tel, "agente", "menú principal")
            return [M.AGENTE, self._preguntar_algo_mas(tel)]
        if norm.isdigit():                              # un número que no es una opción
            return [M.con_botones(M.OPCION_INVALIDA + "\n\n" + M.MENU_PRINCIPAL, M.BOTONES_MENU)]
        self.db.guardar_conversacion(tel, "inicio")     # contó directamente lo que pasó: lo clasifica el modelo
        return self._inicio(tel, texto, norm, {})

    def _describiendo(self, tel, texto, norm, datos):
        if not norm:
            return [M.PEDIR_DESCRIPCION]
        if len(norm.split()) < 3 and not datos.get("pidio_detalle"):   # "ok", "si", "hola": no es una descripción
            pred = self.modelo.predecir(texto)
            if pred["tipo"] == "Otro" or pred["confianza"] < self.modelo.tau:
                self.db.guardar_conversacion(tel, "describiendo", {"pidio_detalle": True})
                return [M.PEDIR_MAS_DETALLE]
        self.db.guardar_conversacion(tel, "inicio")
        return self._inicio(tel, texto, norm, {}, quiere_pqrs=True)

    def _inicio(self, tel, texto, norm, datos, quiere_pqrs=False):
        if not norm:
            return [M.SIN_CONTENIDO]
        m = RADICADO_RE.search(texto)
        if m:
            return self._consultar(tel, f"PQRS-{m.group(1)}-{int(m.group(2)):05d}")

        traduccion = getattr(self, "_traduccion", None) or self._traducir(texto)
        aviso = [M.TRADUCCION.format(traduccion=traduccion)] if traduccion else []
        pred = self.modelo.predecir(traduccion or texto)
        log.info("modelo: %s", {k: v for k, v in pred.items() if k != "probabilidades"})
        tipo, conf, intencion = pred["tipo"], pred["confianza"], pred["intencion"]

        # regla R2: preguntar en vez de adivinar (también si el usuario ya dijo que es una PQRS y el modelo no lo ve)
        if conf < self.modelo.tau or (quiere_pqrs and tipo == "Otro"):
            self.db.guardar_conversacion(tel, "eligiendo_tipo", {"descripcion": texto, "intencion": intencion,
                                                                 "confianza": conf, "traduccion": traduccion})
            return aviso + [M.MENU]
        if tipo == "Otro":
            if intencion == "saludo":
                self.db.guardar_conversacion(tel, "menu_principal")
                return [M.con_botones(M.BIENVENIDA_WAY if _tiene_way(texto) else M.BIENVENIDA, M.BOTONES_MENU)]
            if intencion == "agradecimiento":
                return [M.AGRADECIMIENTO]
            if intencion == "sin_contenido":
                return [M.SIN_CONTENIDO]
            return [M.FUERA_DE_ALCANCE]
        if intencion == "consultar_estado":
            self.db.guardar_conversacion(tel, "pidiendo_radicado")
            return [M.PEDIR_RADICADO]

        if INTENCION_TIPO.get(intencion) != tipo:      # intención incoherente con el tipo: no se menciona
            intencion = "sin_especificar"
        self.db.guardar_conversacion(tel, "confirmando", {"descripcion": texto, "tipo": tipo, "intencion": intencion,
                                                          "confianza": conf, "origen": "modelo",
                                                          "traduccion": traduccion})
        saludo = ["¡Jamaya! 👋"] if _tiene_way(texto) and _primera_palabra(norm) in {"hola", "buenos", "jamaya"} else []
        return saludo + aviso + [self._texto_confirmar(tipo, intencion)]

    def _confirmando(self, tel, texto, norm, datos):
        if norm in SI or _primera_palabra(norm) in {"si", "aa"}:
            self.db.guardar_conversacion(tel, "pidiendo_documento", datos)
            return [M.PEDIR_DOCUMENTO]
        if norm in NO or _primera_palabra(norm) == "no":
            datos.update(origen="menu")
            self.db.guardar_conversacion(tel, "eligiendo_tipo", datos)
            return [M.MENU]
        return self._mensaje_nuevo_o_repetir(tel, texto, norm, datos, M.OPCION_INVALIDA)

    def _eligiendo_tipo(self, tel, texto, norm, datos):
        tipo = OPCIONES_MENU.get(norm) or next((t for p, t in PALABRAS_MENU.items() if p in norm.split()), None)
        if not tipo:
            return self._mensaje_nuevo_o_repetir(tel, texto, norm, datos, M.OPCION_INVALIDA + "\n\n" + M.MENU)
        intencion = datos.get("intencion")
        datos.update(tipo=tipo, origen="menu",
                     intencion=intencion if INTENCION_TIPO.get(intencion) == tipo else "sin_especificar")
        self.db.guardar_conversacion(tel, "pidiendo_documento", datos)
        return [M.PEDIR_DOCUMENTO]

    def _pidiendo_documento(self, tel, texto, norm, datos):
        solo_digitos = re.sub(r"[.\s-]", "", texto)
        m = re.search(r"\d{5,12}", solo_digitos)
        if m:
            documento = m.group(0)
        elif "no tengo" in norm or norm in {"no", "ninguno", "nnojo"}:
            documento = None
        else:
            intentos = datos.get("intentos_doc", 0) + 1
            if intentos < 2:
                datos["intentos_doc"] = intentos
                self.db.guardar_conversacion(tel, "pidiendo_documento", datos)
                return [M.DOCUMENTO_INVALIDO]
            documento = None                           # no bloquear al usuario: se radica sin documento
        radicado = self.db.radicar(tel, datos["tipo"], datos.get("intencion"), datos["descripcion"], documento,
                                   datos.get("confianza"), datos.get("origen", "modelo"), datos.get("traduccion"))
        return [M.RADICADO.format(tipo_corto=M.TIPO_CORTO[datos["tipo"]], radicado=radicado),
                self._preguntar_algo_mas(tel)]

    def _pidiendo_radicado(self, tel, texto, norm, datos):
        m = RADICADO_RE.search(texto)
        if not m:
            return self._mensaje_nuevo_o_repetir(tel, texto, norm, datos, M.PEDIR_RADICADO)
        self.db.guardar_conversacion(tel, "inicio")
        return self._consultar(tel, f"PQRS-{m.group(1)}-{int(m.group(2)):05d}")

    # ── utilidades ───────────────────────────────────────────────────────────────
    def _consultar(self, tel, radicado):
        r = self.db.buscar(radicado)
        if not r or r["telefono"] != tel:              # solo el dueño puede consultar su radicado
            return [M.RADICADO_NO_ENCONTRADO.format(radicado=radicado)]
        resp = f"\nRespuesta: {r['respuesta']}" if r.get("respuesta") else ""
        return [M.INFO_RADICADO.format(radicado=r["radicado"], tipo_corto=M.TIPO_CORTO[r["tipo"]],
                                       estado=M.ESTADO_RADICADO[r["estado"]], respuesta=resp),
                self._preguntar_algo_mas(tel)]

    def _mensaje_nuevo_o_repetir(self, tel, texto, norm, datos, repetir):
        """Si en medio de una pregunta el usuario escribe un mensaje largo, se trata como una PQRS nueva."""
        if len(norm.split()) >= 5:
            self.db.guardar_conversacion(tel, "inicio")
            return self._inicio(tel, texto, norm, {})
        self.db.guardar_conversacion(tel, self.db.leer_conversacion(tel, self.minutos)[0], datos)
        return [repetir]

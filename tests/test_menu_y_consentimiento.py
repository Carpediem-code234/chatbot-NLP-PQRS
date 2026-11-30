"""Menú principal con botones tras el saludo y autorización de tratamiento de datos (Ley 1581 de 2012)."""
import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from app import mensajes as M
from app.almacen import Almacen
from app.config import Config
from app.dialogo import Dialogo, Modelo
from app.main import crear_app
from app.whatsapp import extraer_mensajes, payload_botones
from src.config import MODELO

pytestmark = pytest.mark.skipif(not MODELO.exists(), reason="Falta el modelo: ejecuta python -m src.entrenar")
INICIO_CONFIRMAR = M.CONFIRMAR.split("{")[0]


@pytest.fixture(scope="module")
def modelo():
    return Modelo(MODELO)


@pytest.fixture
def bot(tmp_path, modelo):
    """Bot con el consentimiento ya aceptado (para probar el menú)."""
    return Dialogo(Almacen(tmp_path / "t.db"), modelo, exigir_consentimiento=False)


@pytest.fixture
def bot_nuevo(tmp_path, modelo):
    """Bot que exige la autorización, como en producción."""
    return Dialogo(Almacen(tmp_path / "c.db"), modelo)


def charla(bot, tel, *mensajes):
    out = []
    for m in mensajes:
        out = bot.responder(tel, m)
    return out


# ── botones ──────────────────────────────────────────────────────────────────────────────────────
def test_titulos_de_botones_caben_en_whatsapp():
    for _, titulo in M.BOTONES_MENU + M.BOTONES_SI_NO + M.BOTONES_CONSENTIMIENTO:
        assert len(titulo.encode("utf-16-le")) // 2 <= 20        # límite de Meta: 20 caracteres


def test_textos_con_botones_caben_en_un_mensaje_interactivo():
    for texto in (M.BIENVENIDA, M.BIENVENIDA_WAY, M.CONSENTIMIENTO, M.CONSENTIMIENTO_COMPLETO):
        assert len(texto) <= 1024


def test_payload_de_botones():
    p = payload_botones("573000000000", "¿Qué quieres hacer?", M.BOTONES_MENU)
    assert p["type"] == "interactive" and p["interactive"]["type"] == "button"
    botones = p["interactive"]["action"]["buttons"]
    assert [b["reply"]["id"] for b in botones] == ["1", "2", "3"]


def test_boton_tocado_llega_como_su_numero():
    payload = {"entry": [{"changes": [{"value": {"messages": [{"id": "w1", "from": "57", "type": "interactive",
               "interactive": {"type": "button_reply", "button_reply": {"id": "2", "title": "🔎 Ver mi trámite"}}}]}}]}]}
    assert extraer_mensajes(payload)[0].texto == "2"


# ── menú principal ───────────────────────────────────────────────────────────────────────────────
def test_saludo_muestra_menu_con_botones(bot):
    r = charla(bot, "1", "hola")
    assert r == [M.BIENVENIDA]
    assert [i for i, _ in r[0].botones] == ["1", "2", "3"]


def test_opcion_1_pide_la_descripcion_y_sigue_el_tramite(bot):
    assert charla(bot, "2", "hola", "1") == [M.PEDIR_DESCRIPCION]
    r = charla(bot, "2", "no me han entregado la insulina de mi mamá")
    assert r == [M.MENU] or (r[0].startswith(INICIO_CONFIRMAR) and r[0].botones == M.BOTONES_SI_NO)


def test_si_eligio_poner_pqrs_nunca_responde_fuera_de_tema(bot):
    assert charla(bot, "3", "hola", "1", "ok") == [M.PEDIR_MAS_DETALLE]      # "ok" no es una descripción
    r = charla(bot, "3", "ok")                                               # si insiste, elige el tipo en el menú
    assert r == [M.MENU] or r[0].startswith(INICIO_CONFIRMAR)


def test_opcion_2_pide_el_radicado(bot):
    assert charla(bot, "4", "hola", "2") == [M.PEDIR_RADICADO]


def test_opcion_3_avisa_a_un_funcionario(bot):
    assert charla(bot, "5", "hola", "3") == [M.AGENTE, M.ALGO_MAS]
    assert bot.db.listar_eventos("agente")


def test_palabra_corta_elige_opcion(bot):
    assert charla(bot, "6", "hola", "quiero poner una queja") == [M.PEDIR_DESCRIPCION]


def test_texto_libre_en_el_menu_lo_clasifica_el_modelo(bot):
    r = charla(bot, "7", "hola", "me cobraron una cuota moderadora que no debía pagar")
    assert r == [M.MENU] or r[0].startswith(INICIO_CONFIRMAR)


def test_numero_que_no_es_opcion_repite_el_menu(bot):
    r = charla(bot, "8", "hola", "7")
    assert r[0].startswith(M.OPCION_INVALIDA) and r[0].botones == M.BOTONES_MENU


# ── autorización de datos ────────────────────────────────────────────────────────────────────────
def test_primer_mensaje_pide_autorizacion_y_no_guarda_nada(bot_nuevo):
    r = charla(bot_nuevo, "10", "no me entregaron la insulina")
    assert r == [M.CONSENTIMIENTO] and r[0].botones == M.BOTONES_CONSENTIMIENTO
    assert bot_nuevo.db.listar() == [] and bot_nuevo.db.listar_consentimientos() == []


def test_al_aceptar_atiende_el_mensaje_pendiente(bot_nuevo):
    charla(bot_nuevo, "11", "no me entregaron la insulina de mi papá")
    r = charla(bot_nuevo, "11", "1")
    assert r[0] == M.CONSENTIMIENTO_ACEPTADO
    assert r[1] == M.MENU or r[1].startswith(INICIO_CONFIRMAR)
    assert bot_nuevo.db.listar_consentimientos("11")[0]["decision"] == "acepta"


def test_saludo_y_aceptar_muestra_el_menu(bot_nuevo):
    r = charla(bot_nuevo, "12", "hola", "acepto")
    assert r == [M.CONSENTIMIENTO_ACEPTADO, M.BIENVENIDA]


def test_leer_mas_muestra_el_texto_completo(bot_nuevo):
    r = charla(bot_nuevo, "13", "hola", "3")
    assert r == [M.CONSENTIMIENTO_COMPLETO] and r[0].botones == M.BOTONES_ACEPTO_NO


def test_no_aceptar_descarta_el_mensaje_y_no_radica(bot_nuevo):
    r = charla(bot_nuevo, "14", "me cobraron la consulta", "2")
    assert r == [M.CONSENTIMIENTO_RECHAZADO]
    assert bot_nuevo.db.leer_conversacion("14")[1] == {}               # el mensaje pendiente se borró
    assert bot_nuevo.db.listar_consentimientos("14")[0]["decision"] == "rechaza"
    assert charla(bot_nuevo, "14", "me cobraron la consulta otra vez")[-1] == M.CONSENTIMIENTO   # sigue pidiendo


def test_puede_cambiar_de_opinion(bot_nuevo):
    charla(bot_nuevo, "15", "hola", "no acepto")
    assert charla(bot_nuevo, "15", "acepto")[0] == M.CONSENTIMIENTO_ACEPTADO


def test_una_queja_que_empieza_por_no_no_cuenta_como_rechazo(bot_nuevo):
    charla(bot_nuevo, "16", "hola")
    r = charla(bot_nuevo, "16", "no me han dado la cita con el especialista")
    assert r[0] == M.CONSENTIMIENTO_REPETIR                          # se vuelve a pedir; no se rechaza


def test_urgencia_se_atiende_sin_autorizacion_y_sin_guardar_el_texto(bot_nuevo):
    assert charla(bot_nuevo, "17", "mi bebe no respira") == [M.URGENCIA]
    ev = bot_nuevo.db.listar_eventos("urgencia")
    assert ev and ev[0]["detalle"] is None


def test_revocar_retira_el_permiso(bot_nuevo):
    charla(bot_nuevo, "18", "hola", "1")
    assert charla(bot_nuevo, "18", "revocar") == [M.CONSENTIMIENTO_REVOCADO]
    assert not bot_nuevo.db.consentimiento_vigente("18", M.VERSION_CONSENTIMIENTO)
    assert charla(bot_nuevo, "18", "quiero una cita")[-1] == M.CONSENTIMIENTO


def test_nueva_version_del_texto_vuelve_a_pedir_permiso(bot_nuevo):
    bot_nuevo.db.registrar_consentimiento("19", "acepta", "0.9-anterior")
    assert charla(bot_nuevo, "19", "hola") == [M.CONSENTIMIENTO]


# ── por el webhook: los botones salen como mensaje interactivo ─────────────────────────────────────
class WhatsAppConBotones:
    def __init__(self):
        self.textos, self.botones = [], []

    async def enviar_texto(self, tel, cuerpo):
        self.textos.append(cuerpo); return True

    async def enviar_botones(self, tel, cuerpo, botones):
        self.botones.append((cuerpo, tuple(botones))); return True

    async def marcar_leido(self, msg_id):
        pass


def test_webhook_envia_botones_y_registra_la_autorizacion(tmp_path):
    secreto = "s"
    cfg = Config(wa_token="x", phone_number_id="1", verify_token="t", app_secret=secreto, admin_token="adm",
                 db_path=tmp_path / "w.db", modelo_path=MODELO)
    wa = WhatsAppConBotones()

    def enviar(c, i, texto):
        cuerpo = json.dumps({"entry": [{"changes": [{"value": {"messages": [
            {"from": "573001112233", "id": f"wamid.{i}", "type": "text", "text": {"body": texto}}]}}]}]}).encode()
        firma = "sha256=" + hmac.new(secreto.encode(), cuerpo, hashlib.sha256).hexdigest()
        assert c.post("/webhook", content=cuerpo, headers={"X-Hub-Signature-256": firma}).status_code == 200

    with TestClient(crear_app(cfg, wa)) as c:
        enviar(c, 1, "hola")
        enviar(c, 2, "1")
        assert wa.botones[0] == (M.CONSENTIMIENTO, M.BOTONES_CONSENTIMIENTO)
        assert wa.textos[0] == M.CONSENTIMIENTO_ACEPTADO and wa.botones[1] == (M.BIENVENIDA, M.BOTONES_MENU)
        r = c.get("/api/consentimientos", headers={"X-Admin-Token": "adm"})
        assert r.status_code == 200 and r.json()[0]["decision"] == "acepta"


# ── cierre de la conversación ────────────────────────────────────────────────────────────────────
def radicar(bot, tel):
    """Lleva una conversación hasta el radicado sin depender de lo que prediga el modelo."""
    charla(bot, tel, "hola", "1", "algo pasó con mi cita")
    estado = bot.db.leer_conversacion(tel)[0]
    if estado == "confirmando":
        charla(bot, tel, "2")
    charla(bot, tel, "3")                                            # menú de tipos: reclamo
    return charla(bot, tel, "no tengo")


def test_tras_radicar_pregunta_si_necesita_algo_mas(bot):
    r = radicar(bot, "30")
    assert "PQRS-" in r[0] and r[1] == M.ALGO_MAS and r[1].botones == M.BOTONES_ALGO_MAS


def test_terminar_se_despide(bot):
    radicar(bot, "31")
    assert charla(bot, "31", "2") == [M.DESPEDIDA]
    assert bot.db.leer_conversacion("31")[0] == "inicio"


def test_otra_cosa_vuelve_al_menu(bot):
    radicar(bot, "32")
    r = charla(bot, "32", "1")
    assert r == [M.MENU_PRINCIPAL] and r[0].botones == M.BOTONES_MENU


def test_gracias_despues_del_tramite_cierra(bot):
    radicar(bot, "33")
    assert charla(bot, "33", "muchas gracias") == [M.DESPEDIDA]


def test_chao_fuera_de_un_tramite_se_despide(bot):
    assert charla(bot, "34", "hola", "chao") == [M.DESPEDIDA]


def test_consultar_estado_tambien_pregunta_algo_mas(bot):
    import re
    rad = re.search(r"PQRS-\d{8}-\d{5}", radicar(bot, "35")[0]).group(0)
    charla(bot, "35", "2")
    r = charla(bot, "35", f"como va mi {rad}")
    assert "Estado:" in r[0] and r[1] == M.ALGO_MAS


# ── inactividad ──────────────────────────────────────────────────────────────────────────────────
from datetime import datetime, timedelta                                   # noqa: E402

from app.inactividad import revisar_inactivas                              # noqa: E402


def envejecer(db, tel, minutos):
    viejo = (datetime.now() - timedelta(minutes=minutos)).isoformat(timespec="seconds")
    with db.cx:
        db.cx.execute("UPDATE conversaciones SET actualizado = ? WHERE telefono = ?", (viejo, tel))


class WhatsAppAnotador:
    def __init__(self):
        self.enviados = []

    async def enviar_texto(self, tel, cuerpo):
        self.enviados.append((tel, cuerpo)); return True


def revisar(db):
    import asyncio
    wa = WhatsAppAnotador()
    acciones = asyncio.run(revisar_inactivas(db, wa, minutos_aviso=10, minutos_cierre=30))
    return acciones, wa.enviados


def test_aviso_de_inactividad_una_sola_vez(bot):
    charla(bot, "40", "hola", "1")                                   # describiendo
    envejecer(bot.db, "40", 12)
    acciones, enviados = revisar(bot.db)
    assert acciones == [("40", "aviso")] and enviados[0][1] == M.AVISO_INACTIVIDAD.format(minutos=20)
    assert revisar(bot.db)[0] == []                                  # no se repite
    assert bot.db.leer_conversacion("40")[0] == "describiendo"       # el reloj no se reinicia


def test_cierre_radica_si_ya_confirmo_el_tipo(bot):
    charla(bot, "41", "hola", "1", "algo pasó con mi cita")
    if bot.db.leer_conversacion("41")[0] == "confirmando":
        charla(bot, "41", "2")
    charla(bot, "41", "4")                                           # sugerencia → pide documento
    envejecer(bot.db, "41", 31)
    acciones, enviados = revisar(bot.db)
    assert acciones == [("41", "radicado")] and "PQRS-" in enviados[0][1]
    assert bot.db.listar()[0]["tipo"] == "Sugerencia" and bot.db.listar()[0]["documento"] is None


def test_cierre_sin_radicar_si_no_confirmo(bot):
    charla(bot, "42", "hola", "1")
    envejecer(bot.db, "42", 31)
    acciones, enviados = revisar(bot.db)
    assert acciones == [("42", "cerrado")] and enviados[0][1] == M.CIERRE_SIN_RADICAR
    assert bot.db.listar() == []


def test_fuera_de_tramite_se_cierra_sin_escribir_y_borra_el_mensaje_pendiente(bot_nuevo):
    charla(bot_nuevo, "43", "me cobraron la consulta")              # espera el permiso con un mensaje guardado
    envejecer(bot_nuevo.db, "43", 31)
    acciones, enviados = revisar(bot_nuevo.db)
    assert acciones == [("43", "cerrado_en_silencio")] and enviados == []
    assert bot_nuevo.db.leer_conversacion("43") == ("inicio", {})


def test_si_vuelve_tras_vencer_se_radica_y_se_le_avisa(bot):
    charla(bot, "44", "hola", "1", "algo pasó con mi cita")
    if bot.db.leer_conversacion("44")[0] == "confirmando":
        charla(bot, "44", "2")
    charla(bot, "44", "3")
    envejecer(bot.db, "44", 45)                                      # el vigilante no alcanzó a pasar
    r = charla(bot, "44", "hola")
    assert "PQRS-" in r[0] and r[0].startswith("⏰") and r[1] == M.BIENVENIDA


# ── idiomas ──────────────────────────────────────────────────────────────────────────────────────
from app import mensajes_wayuu                                             # noqa: E402


def test_catalogo_wayuu_coherente():
    for clave, valor in mensajes_wayuu.TEXTOS.items():
        assert hasattr(M, clave), f"{clave} no existe en app/mensajes.py"
        original = getattr(M, clave)
        if isinstance(original, str):
            import re
            assert set(re.findall(r"\{(\w+)\}", valor)) == set(re.findall(r"\{(\w+)\}", original)), clave
    if mensajes_wayuu.HABILITADO:
        assert mensajes_wayuu.faltantes() == [] and mensajes_wayuu.VALIDADO_POR
        assert mensajes_wayuu.TEXTOS["VERSION_CONSENTIMIENTO"] != M.VERSION_CONSENTIMIENTO


def test_sin_catalogo_no_ofrece_idioma(bot):
    assert not mensajes_wayuu.HABILITADO or mensajes_wayuu.TEXTOS
    if not mensajes_wayuu.HABILITADO:
        assert charla(bot, "50", "jamayaa") == [M.BIENVENIDA_WAY]


@pytest.fixture
def wayuu_de_prueba(monkeypatch):
    """Catálogo FICTICIO solo para probar el mecanismo: marca cada texto con [way]."""
    textos = {k: "[way] " + getattr(M, k) for k in ("IDIOMA_ELEGIDO", "BIENVENIDA", "BIENVENIDA_WAY", "MENU_PRINCIPAL",
                                                    "CONSENTIMIENTO",
                                                    "CONSENTIMIENTO_ACEPTADO", "PEDIR_DESCRIPCION")}
    textos["VERSION_CONSENTIMIENTO"] = "prueba-way"
    monkeypatch.setattr(mensajes_wayuu, "HABILITADO", True)
    monkeypatch.setattr(mensajes_wayuu, "TEXTOS", textos)
    return textos


def test_mensaje_con_wayuunaiki_ofrece_elegir_idioma(bot, wayuu_de_prueba):
    r = charla(bot, "51", "jamayaa")
    assert r[0].startswith(M.IDIOMA) and r[0].botones == M.BOTONES_IDIOMA
    r = charla(bot, "51", "2")
    assert r[0] == "[way] " + M.IDIOMA_ELEGIDO and r[1] == "[way] " + M.BIENVENIDA_WAY   # atiende el pendiente
    assert bot.db.idioma("51") == "way"
    assert charla(bot, "51", "1") == ["[way] " + M.PEDIR_DESCRIPCION]                 # sigue en wayuunaiki
    assert charla(bot, "51", "chao") == [M.DESPEDIDA_SIN_RADICAR]                     # sin traducción: español


def test_permiso_se_pide_y_registra_en_el_idioma_elegido(bot_nuevo, wayuu_de_prueba):
    charla(bot_nuevo, "52", "jamayaa")
    r = charla(bot_nuevo, "52", "2")
    assert r[1] == "[way] " + M.CONSENTIMIENTO
    charla(bot_nuevo, "52", "1")
    assert bot_nuevo.db.listar_consentimientos("52")[0]["version"] == "prueba-way"


def test_mensaje_en_espanol_no_pregunta_idioma(bot, wayuu_de_prueba):
    assert charla(bot, "53", "hola") == [M.BIENVENIDA]


# ── despedidas en cualquier paso (caso real del 2026-11-30: "Chao" y "Adios" pidiendo el documento) ──────────
def llegar_al_documento(bot, tel, tipo_menu="3"):
    charla(bot, tel, "hola", "1", "algo pasó con mi cita")
    if bot.db.leer_conversacion(tel)[0] == "confirmando":
        charla(bot, tel, "2")
    charla(bot, tel, tipo_menu)
    assert bot.db.leer_conversacion(tel)[0] == "pidiendo_documento"


@pytest.mark.parametrize("despedida", ["Chao", "Adios", "adiós", "gracias, chao", "ok bye", "hasta luego"])
def test_despedida_pidiendo_documento_radica_y_se_despide(bot, despedida):
    tel = "60"                                                       # cada caso usa una base nueva
    llegar_al_documento(bot, tel)
    r = charla(bot, tel, despedida)
    assert len(r) == 1 and "PQRS-" in r[0] and r[0].startswith("Antes de irte")
    assert bot.db.leer_conversacion(tel)[0] == "inicio"
    assert bot.db.listar()[0]["descripcion"] == "algo pasó con mi cita"


def test_despedida_antes_de_confirmar_no_radica(bot):
    charla(bot, "61", "hola", "1", "algo pasó con mi cita")
    assert charla(bot, "61", "adios") == [M.DESPEDIDA_SIN_RADICAR]
    assert bot.db.listar() == []


def test_chao_no_se_guarda_como_descripcion(bot):
    assert charla(bot, "62", "hola", "1", "Chao") == [M.DESPEDIDA_SIN_RADICAR]
    assert bot.db.listar() == [] and bot.db.leer_conversacion("62")[0] == "inicio"


def test_despedida_sin_haber_dado_el_permiso(bot_nuevo):
    charla(bot_nuevo, "63", "me cobraron la consulta")
    assert charla(bot_nuevo, "63", "chao") == [M.DESPEDIDA]
    assert bot_nuevo.db.listar_consentimientos("63") == [] and bot_nuevo.db.leer_conversacion("63") == ("inicio", {})


@pytest.mark.parametrize("texto", ["ya no me dieron la cita", "no me atendieron y me dijeron adios de mala manera"])
def test_frases_que_no_son_despedida(bot, texto):
    from app.dialogo import _es_despedida
    from src.preprocesamiento import normalizar
    assert not _es_despedida(normalizar(texto))


# ── saludo a mitad de la conversación (caso real del 2026-11-30: "Hola" ante "¿Necesitas algo más?") ──────────
def test_hola_despues_de_terminar_un_tramite_muestra_el_menu(bot):
    radicar(bot, "70")
    r = charla(bot, "70", "Hola")
    assert r == [M.BIENVENIDA] and r[0].botones == M.BOTONES_MENU


def test_hola_pidiendo_documento_retoma_la_pregunta(bot):
    llegar_al_documento(bot, "71")
    assert charla(bot, "71", "hola") == [M.SEGUIMOS, M.PEDIR_DOCUMENTO]
    assert bot.db.leer_conversacion("71")[0] == "pidiendo_documento"


def test_hola_confirmando_repite_la_confirmacion_con_botones(bot):
    charla(bot, "72", "no me han entregado la insulina de mi mamá")
    if bot.db.leer_conversacion("72")[0] != "confirmando":
        pytest.skip("el modelo no propuso un tipo con confianza suficiente")
    r = charla(bot, "72", "buenas tardes")
    assert r[0] == M.SEGUIMOS and r[1].startswith(INICIO_CONFIRMAR) and r[1].botones == M.BOTONES_SI_NO


def test_saludo_con_una_queja_no_se_toma_como_saludo(bot):
    llegar_al_documento(bot, "73")
    r = charla(bot, "73", "hola me cobraron la consulta y yo no debía pagar")
    assert r != [M.SEGUIMOS, M.PEDIR_DOCUMENTO]


# ── anular una PQRS radicada (caso real del 2026-11-30: el usuario escribió "Eliminar") ─────────────────
import re as _re                                                           # noqa: E402


def radicado_de(r):
    return _re.search(r"PQRS-\d{8}-\d{5}", "\n".join(r)).group(0)


def test_eliminar_anula_la_unica_pqrs_con_confirmacion(bot):
    rad = radicado_de(radicar(bot, "80"))
    r = charla(bot, "80", "Eliminar")
    assert rad in r[0] and r[0].botones == M.BOTONES_ANULAR
    r = charla(bot, "80", "1")
    assert r[0].startswith("Listo, anulé") and r[1] == M.ALGO_MAS
    assert bot.db.buscar(rad)["estado"] == "anulada"                 # no se borra: queda como anulada
    assert bot.db.listar_eventos("anulacion")[0]["detalle"] == rad
    assert "Anulada" in charla(bot, "80", f"como va mi {rad}")[0]


def test_responder_no_mantiene_la_pqrs(bot):
    rad = radicado_de(radicar(bot, "81"))
    charla(bot, "81", "anular")
    assert charla(bot, "81", "2") == [M.ANULAR_NO, M.ALGO_MAS]
    assert bot.db.buscar(rad)["estado"] == "radicada"


def test_anular_con_el_radicado_escrito(bot):
    rad = radicado_de(radicar(bot, "82"))
    r = charla(bot, "82", f"quiero anular {rad}")
    assert rad in r[0] and r[0].botones == M.BOTONES_ANULAR


def test_con_varias_pqrs_pregunta_cual(bot):
    primero = radicado_de(radicar(bot, "83"))
    charla(bot, "83", "2")
    segundo = radicado_de(radicar(bot, "83"))
    r = charla(bot, "83", "anular")
    assert [i for i, _ in r[0].botones] == ["1", "2"] and [t for _, t in r[0].botones] == [segundo, primero]
    r = charla(bot, "83", "2")                                       # el segundo botón: la más antigua
    assert primero in r[0] and r[0].botones == M.BOTONES_ANULAR


def test_no_se_puede_anular_lo_ajeno(bot):
    rad = radicado_de(radicar(bot, "84"))
    assert charla(bot, "85", f"anular {rad}") == [M.RADICADO_NO_ENCONTRADO.format(radicado=rad)]
    assert bot.db.buscar(rad)["estado"] == "radicada"


def test_no_se_puede_anular_lo_ya_respondido(bot):
    rad = radicado_de(radicar(bot, "86"))
    bot.db.actualizar(rad, estado="respondida", respuesta="Ya le entregamos el medicamento")
    r = charla(bot, "86", "anular")
    assert r == [M.SIN_PQRS_ANULABLES]
    assert "no se puede anular" in charla(bot, "86", f"anular {rad}")[0]


def test_sin_pqrs_no_hay_nada_que_anular(bot):
    assert charla(bot, "87", "eliminar") == [M.SIN_PQRS_ANULABLES]


def test_anular_a_mitad_del_tramite_cancela_lo_que_va(bot):
    llegar_al_documento(bot, "88")
    assert charla(bot, "88", "anular") == [M.CANCELADO]
    assert bot.db.listar() == []


@pytest.mark.parametrize("texto", ["anular mi cita", "me eliminaron la cita del especialista",
                                   "quiero que eliminen el cobro que me hicieron en la farmacia la semana pasada"])
def test_frases_que_no_son_anulacion(texto):
    from app.dialogo import _es_anulacion
    from src.preprocesamiento import normalizar
    assert not _es_anulacion(normalizar(texto), texto)

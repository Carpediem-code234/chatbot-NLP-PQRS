"""Traductor wayuunaiki → español: cuándo se usa, qué guarda y qué pasa si falta o falla."""
import sqlite3

import pytest

from app import mensajes as M
from app import traductor_wayuu as TW
from app.almacen import Almacen
from app.dialogo import Dialogo, Modelo
from src.config import MODELO

pytestmark = pytest.mark.skipif(not MODELO.exists(), reason="Falta el modelo: ejecuta python -m src.entrenar")
WAYUU = "jamü tü süchonkot taya nnojotsü nü'nüin tü ayuuliajaa"          # frase de prueba (3+ palabras, sin español)
TRADUCCION = "no me han entregado el medicamento de mi hija"


class FalsoTraductor:
    def __init__(self, falla=False):
        self.llamadas, self.falla = [], falla

    def a_espanol(self, texto):
        self.llamadas.append(texto)
        if self.falla:
            raise RuntimeError("traductor caído")
        return TRADUCCION


@pytest.fixture(scope="module")
def modelo():
    return Modelo(MODELO)


def bot_con(tmp_path, modelo, traductor):
    return Dialogo(Almacen(tmp_path / "t.db"), modelo, exigir_consentimiento=False, traductor=traductor)


# ── detección ────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("texto", [WAYUU, "ta atapajüin nnojolin ayuulin nia", "niakai müshi ayuuikai nia"])
def test_detecta_mensajes_en_wayuunaiki(texto):
    assert TW.es_wayuunaiki(texto)


@pytest.mark.parametrize("texto", ["no me han entregado la insulina de mi mamá", "jamaya, quiero cita con el tottoolu para mi achon",
                                   "fui por el remedio de mi eii y no habia", "jamayaa", "aa", "me pidieron nneeru",
                                   "KIERO SITA PAL DOTOR", "nesesito la autorisacion pa la terapia", "porfa nesesito medisina"])
def test_no_traduce_espanol_ni_mezclas_ni_mensajes_cortos(texto):
    assert not TW.es_wayuunaiki(texto)


# ── en el diálogo ────────────────────────────────────────────────────────────────────────────────
def test_mensaje_en_wayuunaiki_se_traduce_y_se_avisa(tmp_path, modelo):
    tr = FalsoTraductor()
    bot = bot_con(tmp_path, modelo, tr)
    r = bot.responder("1", WAYUU)
    assert tr.llamadas == [WAYUU]
    assert r[0] == M.TRADUCCION.format(traduccion=TRADUCCION)
    assert r[1] == M.MENU or r[1].startswith(M.CONFIRMAR.split("{")[0])


def test_la_pqrs_guarda_el_original_y_la_traduccion(tmp_path, modelo):
    bot = bot_con(tmp_path, modelo, FalsoTraductor())
    bot.responder("2", WAYUU)
    if bot.db.leer_conversacion("2")[0] == "confirmando":
        bot.responder("2", "2")
    bot.responder("2", "3")                                         # menú de tipos: reclamo
    r = bot.responder("2", "no tengo")
    assert "PQRS-" in r[0]
    p = bot.db.listar()[0]
    assert p["descripcion"] == WAYUU and p["traduccion"] == TRADUCCION


def test_espanol_y_mezclas_no_pasan_por_el_traductor(tmp_path, modelo):
    tr = FalsoTraductor()
    bot = bot_con(tmp_path, modelo, tr)
    bot.responder("3", "no me han entregado la insulina de mi mamá")
    bot.responder("4", "jamaya, quiero cita con el tottoolu para mi achon")
    assert tr.llamadas == []


def test_si_el_traductor_falla_sigue_con_el_glosario(tmp_path, modelo):
    bot = bot_con(tmp_path, modelo, FalsoTraductor(falla=True))
    r = bot.responder("5", WAYUU)
    assert r and not r[0].startswith("🌐")


def test_sin_traductor_funciona_como_antes(tmp_path, modelo):
    bot = bot_con(tmp_path, modelo, None)
    r = bot.responder("6", WAYUU)
    assert r and not r[0].startswith("🌐")


# ── base de datos ────────────────────────────────────────────────────────────────────────────────
def test_base_antigua_recibe_la_columna_traduccion(tmp_path):
    ruta = tmp_path / "vieja.db"
    cx = sqlite3.connect(ruta)
    cx.execute("CREATE TABLE pqrs (id INTEGER PRIMARY KEY AUTOINCREMENT, radicado TEXT UNIQUE, telefono TEXT NOT NULL, "
               "tipo TEXT NOT NULL, intencion TEXT, descripcion TEXT NOT NULL, documento TEXT, confianza REAL, "
               "origen TEXT NOT NULL, estado TEXT NOT NULL DEFAULT 'radicada', respuesta TEXT, creado TEXT NOT NULL, "
               "actualizado TEXT NOT NULL)")
    cx.commit(); cx.close()
    db = Almacen(ruta)
    rad = db.radicar("7", "Reclamo", None, "texto", None, 0.9, "modelo", "traducción")
    assert db.buscar(rad)["traduccion"] == "traducción"


# ── con el modelo real (si está instalado) ─────────────────────────────────────────────────────────
@pytest.mark.skipif(TW.obtener() is None, reason="Traductor no instalado en models/traductor_wayuu/")
def test_traductor_real_entiende_una_frase_del_corpus():
    assert "enfermo" in TW.obtener().a_espanol("niakai müshi ayuuikai nia")


@pytest.mark.skipif(TW.obtener() is None, reason="Traductor no instalado en models/traductor_wayuu/")
def test_vocabulario_corrido_se_detecta_y_se_repara(tmp_path):
    """Caso real del 2026-11-30: al descomprimir otra vez el .zip de Colab, el vocabulario volvió a quedar corrido."""
    import json
    import shutil
    from src.reparar_traductor import reparar
    for f in ("model.bin", "config.json"):                          # los pesos no se copian: enlaces
        (tmp_path / f).symlink_to(TW.RUTA / f)
    shutil.copy(TW.RUTA / "sentencepiece.bpe.model", tmp_path)
    bueno = json.load(open(TW.RUTA / "shared_vocabulary.json", encoding="utf-8"))
    corrido = bueno[:1] + bueno[2:] + ["madeupword0"]                # como lo deja el conversor
    json.dump(corrido, open(tmp_path / "shared_vocabulary.json", "w", encoding="utf-8"), ensure_ascii=False)
    with pytest.raises(ValueError, match="desalineado"):
        TW.TraductorWayuu(tmp_path)
    assert reparar(tmp_path).startswith("Vocabulario reparado")
    assert json.load(open(tmp_path / "shared_vocabulary.json", encoding="utf-8")) == bueno
    assert "enfermo" in TW.TraductorWayuu(tmp_path).a_espanol("niakai müshi ayuuikai nia")


def test_urgencia_escrita_en_wayuunaiki_se_detecta_por_la_traduccion(tmp_path, modelo):
    class Urgente(FalsoTraductor):
        def a_espanol(self, texto):
            self.llamadas.append(texto); return "mi hijo no puede respirar y tiene los labios morados"
    tr = Urgente()
    bot = Dialogo(Almacen(tmp_path / "u.db"), modelo, traductor=tr)        # con permiso de datos exigido
    assert bot.responder("8", WAYUU) == [M.URGENCIA]                        # aun sin haber aceptado
    assert len(tr.llamadas) == 1                                            # se tradujo una sola vez


def test_el_mensaje_se_traduce_una_sola_vez(tmp_path, modelo):
    tr = FalsoTraductor()
    bot_con(tmp_path, modelo, tr).responder("9", WAYUU)
    assert tr.llamadas == [WAYUU]


def test_traduccion_degenerada_se_descarta(tmp_path, modelo):
    """Caso real del 2026-11-30: el traductor devolvió "PASIVA PASIVA LA PASIVA ..." y se le mostró al usuario."""
    class Repetidor(FalsoTraductor):
        def a_espanol(self, texto):
            self.llamadas.append(texto); return "PASIVA PASIVA LA PASIVA PASIVA LA PASIVA LA PASIVA"
    bot = bot_con(tmp_path, modelo, Repetidor())
    r = bot.responder("10", WAYUU)
    assert r and not r[0].startswith("🌐")

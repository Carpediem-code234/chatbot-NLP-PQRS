"""BETO con M3 de respaldo (app/modelo.py): carga, discrepancia al descartar, fallos y #nuevo."""
import joblib
import numpy as np
import pytest

from app import mensajes as M
from app.almacen import Almacen
from app.config import Config
from app.dialogo import Dialogo
from app.modelo import Modelo, ModeloConRespaldo, cargar_modelo
from src.config import MODELO, RAIZ


class Fijo:
    """Clasificador que siempre responde lo mismo."""

    def __init__(self, clase, conf=0.95, error=False):
        self.classes_, self.conf, self.error = np.array([clase, "otra"], dtype=object), conf, error

    def predict_proba(self, D):
        if self.error:
            raise RuntimeError("pesos ausentes")
        return np.tile([self.conf, 1 - self.conf], (len(D), 1))

    def predict(self, D):
        return np.repeat(self.classes_[0], len(D))


def guardar(ruta, tipo, intencion, conf=0.95, tau=0.7, error=False):
    joblib.dump({"tipo": Fijo(tipo, conf, error), "intencion": Fijo(intencion), "tau": tau}, ruta)
    return ruta


@pytest.fixture
def con(tmp_path):
    def armar(principal, respaldo):
        return ModeloConRespaldo(Modelo(guardar(tmp_path / "beto.joblib", *principal)),
                                 Modelo(guardar(tmp_path / "m3.joblib", *respaldo)))
    return armar


def dialogo(tmp_path, modelo, **k):
    return Dialogo(Almacen(tmp_path / "t.db"), modelo, exigir_consentimiento=False, **k)


@pytest.mark.parametrize("respaldo, duda", [
    (("Queja", "mal_trato", 0.9), True),            # M3 ve una queja
    (("Otro", "felicitacion", 0.55), True),         # M3 también dice Otro, pero duda
    (("Otro", "felicitacion", 0.9), False)])        # los dos están seguros: se descarta
def test_antes_de_descartar_consulta_a_m3(con, tmp_path, respaldo, duda):
    m = con(("Otro", "felicitacion"), respaldo)
    assert m.predecir("la señora fue muy rara conmigo")["duda"] is duda
    assert dialogo(tmp_path, m).responder("1", "la señora fue muy rara conmigo") == [M.MENU if duda else M.FUERA_DE_ALCANCE]


def test_un_saludo_o_una_pqrs_no_consultan_a_m3(con):
    for principal in (("Otro", "saludo"), ("Queja", "mal_trato")):
        m = con(principal, ("Reclamo", "cobro_indebido"))
        m.respaldo.predecir = lambda t: pytest.fail("no debía consultar el respaldo")
        assert not m.predecir("buenas a todos")["duda"]


def test_si_beto_falla_a_mitad_de_servicio_responde_m3(con):
    m = con(("Queja", "mal_trato"), ("Reclamo", "cobro_indebido", 0.66, 0.65))
    m.principal.m_tipo.error = True
    pred = m.predecir("me cobraron de más")
    assert (pred["tipo"], pred["modelo"]) == ("Reclamo", "m3")
    assert not pred["duda"]                         # con el τ de M3 (0,65), no con el de BETO (0,7)


def test_si_beto_no_carga_el_bot_usa_m3(tmp_path):
    m3 = guardar(tmp_path / "m3.joblib", "Reclamo", "cobro_indebido")
    roto = guardar(tmp_path / "beto.joblib", "Queja", "mal_trato", error=True)      # el .joblib abre, los pesos no
    for ruta in (tmp_path / "no_existe.joblib", roto):
        m = cargar_modelo(ruta, m3)
        assert isinstance(m, Modelo) and m.nombre == "m3"
    with pytest.raises(FileNotFoundError):
        cargar_modelo(tmp_path / "no_existe.joblib", tmp_path / "tampoco.joblib")


def test_m3_solo_si_es_el_modelo_configurado(tmp_path):
    m3 = guardar(tmp_path / "m3.joblib", "Reclamo", "cobro_indebido")
    assert isinstance(cargar_modelo(m3, m3), Modelo)
    assert isinstance(cargar_modelo(guardar(tmp_path / "beto.joblib", "Queja", "mal_trato"), m3), ModeloConRespaldo)


def test_modelo_path_vacio_o_relativo(monkeypatch):
    monkeypatch.setenv("MODELO_PATH", "")
    assert Config().modelo_path == MODELO
    monkeypatch.setenv("MODELO_PATH", "models/beto/modelo_beto.joblib")
    assert Config().modelo_path == RAIZ / "models" / "beto" / "modelo_beto.joblib"


def test_nuevo_avisa_que_beto_no_se_reentrena(con, tmp_path, monkeypatch):
    import app.dialogo as dlg

    class FalsoReentrenador:
        def __init__(self, al_terminar):
            self.al_terminar = al_terminar

        def lanzar(self, tel):
            return True

    monkeypatch.setattr(dlg, "Reentrenador", FalsoReentrenador)
    avisos = []
    m = con(("Queja", "mal_trato"), ("Reclamo", "cobro_indebido"))
    bot = dialogo(tmp_path, m, modelo_path=tmp_path / "beto.joblib", notificar=lambda tel, t: avisos.append(t))
    assert "respaldo (M3)" in bot._pedir_reentreno("57300")
    guardar(tmp_path / "m3.joblib", "Peticion", "solicitar_cita")       # lo que deja el reentrenamiento
    bot._fin_reentreno("57300", True, "F1 0,80")
    assert "BETO, que *no cambió*" in avisos[0] and "src.preparar_beto" in avisos[0]
    assert bot.modelo.predecir("x")["tipo"] == "Queja" and bot.modelo.respaldo.predecir("x")["tipo"] == "Peticion"

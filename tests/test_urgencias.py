"""Reglas de urgencia: no retroceder en data/seguridad/urgencias.csv y no callar una emergencia que sigue ocurriendo."""
import pytest

from app.seguridad import revisar
from src.evaluar_urgencias import medir


@pytest.mark.parametrize("conjunto, minimo, maximo_falsas", [("ajuste", 40, 2), ("control", 39, 1), ("final", 18, 1)])
def test_no_retrocede(conjunto, minimo, maximo_falsas):
    d = medir(conjunto)
    assert d[d.esperado == "urgencia"].alarma.sum() >= minimo
    assert d[d.esperado == "normal"].alarma.sum() <= maximo_falsas


@pytest.mark.parametrize("texto", [
    "hace dos semanas tiene la herida y le sale mucha sangre, necesito cita",
    "el mes pasado le dio un infarto y otra vez le duele el pecho, quiero cita",
    "hace un mes me quiero morir, necesito cita con psicologia",
    "hace tres meses le dan convulsiones y quiero cita",
    "tuvo un accidente hace un mes y hoy no despierta, necesito una cita"])
def test_un_hecho_pasado_que_sigue_ocurriendo_es_urgencia(texto):
    assert revisar(texto) == "urgencia"


@pytest.mark.parametrize("texto", [
    "yo tomo pastillas para la presion y no me las dan", "no puedo hablar con un asesor",
    "llamo a la eps y no contesta", "me muero de la rabia", "el call center no responde",
    "hace un mes tuve un accidente y necesito la epicrisis"])
def test_no_es_urgencia(texto):
    assert revisar(texto) != "urgencia"

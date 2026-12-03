"""Empaquetado de datos para reentrenar BETO y aviso de BETO desactualizado."""
import hashlib
import json
import logging
import zipfile
from pathlib import Path
from types import SimpleNamespace

import joblib

from app.modelo import revisar_huella
from src import preparar_beto
from src.datos import cargar_todo
from src.preparar_beto import MANIFIESTO, empaquetar, estado, huella_de_beto
from src.tabla_predicciones import huella

RAIZ = Path(__file__).resolve().parents[1]


def test_el_zip_lleva_los_datos_y_la_huella_que_obtiene_el_equipo_local(tmp_path):
    destino = tmp_path / "datos_beto.zip"
    m = empaquetar(destino)
    D = cargar_todo()
    assert m["esperado"] == {"d": len(D["d"]), "train": len(D["train"]), "val": len(D["val"]),
                             "test": len(D["test"]), "externo": len(D["externo"]), "huella": huella(D["d"])}
    with zipfile.ZipFile(destino) as z:
        assert json.loads(z.read(MANIFIESTO)) == m
        nombres = set(z.namelist()) - {MANIFIESTO}
        assert nombres == set(m["archivos"])
        assert {"data/raw/pqrs_salud_sintetico.csv", "data/raw/pqrs_test_externo.csv"} <= nombres
        for n in nombres:
            # la misma regla con que el notebook 05 acepta el zip
            assert n.startswith("data/raw/") and n.endswith(".csv") and n.count("/") == 2
            assert hashlib.sha256(z.read(n)).hexdigest() == m["archivos"][n] == \
                hashlib.sha256((RAIZ / n).read_bytes()).hexdigest()


def _beto_falso(tmp_path, huella_datos):
    carpeta = tmp_path / "tipo"
    carpeta.mkdir()
    (carpeta / "beto.json").write_text(json.dumps({"huella_datos": huella_datos}), encoding="utf-8")
    ruta = tmp_path / "modelo_beto.joblib"
    joblib.dump({"tipo": SimpleNamespace(ruta=str(carpeta)), "intencion": None, "tau": 0.7}, ruta)
    return ruta


def test_estado_compara_la_huella_de_beto_con_la_de_los_datos(tmp_path):
    ruta = _beto_falso(tmp_path, "abc")
    assert huella_de_beto(ruta) == "abc"
    assert estado(ruta, huella_actual="abc")["al_dia"] is True
    assert estado(ruta, huella_actual="xyz")["al_dia"] is False
    assert estado(tmp_path / "no_existe.joblib", huella_actual="abc")["al_dia"] is None


def test_el_bot_avisa_en_el_log_si_beto_quedo_desactualizado(tmp_path, monkeypatch, caplog):
    ruta = _beto_falso(tmp_path, "vieja")
    monkeypatch.setattr(preparar_beto, "huella", lambda d: "nueva")
    monkeypatch.setattr(preparar_beto, "cargar_todo", lambda: {"d": None})
    modelo = SimpleNamespace(ruta=ruta, m_tipo=SimpleNamespace(ruta=str(tmp_path / "tipo")))
    with caplog.at_level(logging.WARNING, logger="pqrs-bot"):
        e = revisar_huella(modelo, en_segundo_plano=False)
    assert e["al_dia"] is False
    assert "BETO se entrenó con otros datos" in caplog.text and "src.preparar_beto" in caplog.text


def test_m3_no_se_revisa(tmp_path):
    """M3 no guarda beto.json: no hay nada que comparar ni datos que cargar."""
    assert revisar_huella(SimpleNamespace(ruta=tmp_path / "m3.joblib", m_tipo=object()), en_segundo_plano=False) is None


def test_un_error_al_revisar_no_tumba_el_bot(tmp_path, monkeypatch, caplog):
    ruta = _beto_falso(tmp_path, "vieja")
    monkeypatch.setattr(preparar_beto, "cargar_todo", lambda: 1 / 0)
    modelo = SimpleNamespace(ruta=ruta, m_tipo=SimpleNamespace(ruta=str(tmp_path / "tipo")))
    with caplog.at_level(logging.WARNING, logger="pqrs-bot"):
        assert revisar_huella(modelo, en_segundo_plano=False) is None
    assert "No se pudo comparar BETO" in caplog.text


def test_el_notebook_05_por_defecto_reproduce_el_04_y_recalibra_con_sus_semillas():
    resumen = json.loads((RAIZ / "results" / "beto" / "resumen_beto.json").read_text(encoding="utf-8"))
    nb = json.loads((RAIZ / "notebooks" / "05_beto_ct2_colab.ipynb").read_text(encoding="utf-8"))
    ns = {}
    exec(next(s for s in ("".join(c["source"]) for c in nb["cells"]) if s.startswith("REPO = ")), ns)
    assert ns["DATOS_LOCALES"] is False
    assert ns["SEMILLAS_CALIBRACION"] == resumen["hiperparametros"]["semillas"]
    fuentes = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert '"manifiesto.json"' in fuentes and preparar_beto.MANIFIESTO == "manifiesto.json"

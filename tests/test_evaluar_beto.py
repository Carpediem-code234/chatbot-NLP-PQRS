"""Medición local de BETO (src/evaluar_beto.py) con un BERT diminuto en lugar de los modelos reales."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ctranslate2")

from app.dialogo import Modelo
from src.beto_ct2 import WordPiece, convertir
from src.config import RAIZ
from src.evaluar_beto import evaluar
from tests.test_beto_ct2 import CLASES, CONFIG, VOCAB, bert_numpy, pesos_al_azar

TEXTOS = ["no me entregaron la insulina", "citas", "la cita no", "me entregaron la cita", "no la insulina no"]


@pytest.fixture
def carpeta(tmp_path):
    """Lo mismo que deja notebooks/05_beto_ct2_colab.ipynb en beto_ct2.zip."""
    p, t = pesos_al_azar(), WordPiece(VOCAB, 32)
    for tarea in ("tipo", "intencion"):
        convertir(p, CONFIG, VOCAB, CLASES, tmp_path / tarea, "float32", max_tokens=32)
    ids = [t.codificar(x) for x in TEXTOS]
    logits = np.vstack([bert_numpy(p, i) for i in ids])
    np.savez(tmp_path / "referencia.npz", tipo=logits, intencion=logits, tokens=np.array([json.dumps(i) for i in ids]))
    pd.DataFrame({"conjunto": "externo", "texto_norm": TEXTOS}).to_csv(tmp_path / "referencia_textos.csv", index=False)
    (tmp_path / "resumen_conversion.json").write_text(json.dumps(
        {"cuantizacion": "float32", "tau": 0.7, "temperatura": {"tipo": 1.6, "intencion": 1.1}}), encoding="utf-8")
    return tmp_path


def medir(carpeta):
    return evaluar(carpeta, carpeta / "medicion.json", hilos=(1,), con_traductor=False)


def test_mide_y_arma_un_modelo_que_el_bot_carga(carpeta):
    r = medir(carpeta)
    assert r["fiel"] and r["fidelidad"]["tipo"]["mismos_tokens"] == 1
    assert r["latencia"]["BETO 1 hilos"]["p50_ms"] > 0
    assert json.loads((carpeta / "medicion.json").read_text(encoding="utf-8"))["criterio_3"]["hilos"] == 1
    m = Modelo(carpeta / "modelo_beto.joblib")
    assert m.tau == 0.7 and m.m_tipo.temperatura == 1.6 and m.m_int.temperatura == 1.1
    assert m.predecir("No me entregaron la insulina")["tipo"] in CLASES


def test_detecta_predicciones_distintas_de_la_referencia(carpeta):
    ref = dict(np.load(carpeta / "referencia.npz"))
    np.savez(carpeta / "referencia.npz", **{**ref, "tipo": -ref["tipo"]})
    r = medir(carpeta)
    assert not r["fiel"] and not r["fidelidad"]["tipo"]["cumple"] and r["fidelidad"]["intencion"]["cumple"]


def test_sin_los_modelos_explica_que_falta(tmp_path):
    with pytest.raises(SystemExit, match="beto_ct2.zip"):
        medir(tmp_path)


def test_el_notebook_05_usa_el_tau_y_las_temperaturas_del_04():
    resumen = json.loads((RAIZ / "results" / "beto" / "resumen_beto.json").read_text(encoding="utf-8"))
    nb = json.loads((RAIZ / "notebooks" / "05_beto_ct2_colab.ipynb").read_text(encoding="utf-8"))
    ns = {}
    exec(next(s for s in ("".join(c["source"]) for c in nb["cells"]) if s.startswith("REPO = ")), ns)
    assert (ns["TAU"], ns["TEMPERATURA"]) == (resumen["tau"], resumen["temperatura"])
    hp = resumen["hiperparametros"]
    assert (ns["LR"], ns["EPOCAS"], ns["LOTE"], ns["MAX_TOKENS"], ns["TEXTO"]) == (
        hp["lr"], hp["epocas"], hp["lote"], hp["max_tokens"], hp["texto"])
    assert ns["ESPERADO"]["huella"] == resumen["particion"]["huella"]

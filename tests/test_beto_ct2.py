"""BETO en CTranslate2 (src/beto_ct2.py), comprobado sin torch: un BERT diminuto con pesos al azar, calculado también
con numpy, debe dar los mismos logits que el modelo convertido."""
import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest

from src.beto_ct2 import ClasificadorBETO, WordPiece, convertir, softmax
from src.config import RAIZ

pytest.importorskip("ctranslate2")

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "no", "me", "entre", "##gar", "##on", "la", "insulina", "niño", "ni", "'",
         "cita", "##s"]
CLASES = ["Peticion", "Queja", "Reclamo"]
CONFIG = {"hidden_act": "gelu", "vocab_size": len(VOCAB), "num_hidden_layers": 2, "num_attention_heads": 2,
          "layer_norm_eps": 1e-12, "position_embedding_type": "absolute"}
TEXTOS = ["no me entregaron la insulina", "citas", "", "la niño xyz 'no'", "no " * 40]


def pesos_al_azar(dim=16, interna=32, capas=2, posiciones=64):
    r = np.random.RandomState(0)
    p = {"bert.embeddings.word_embeddings.weight": r.normal(0, .5, (len(VOCAB), dim)),
         "bert.embeddings.token_type_embeddings.weight": r.normal(0, .5, (2, dim)),
         "bert.embeddings.position_embeddings.weight": r.normal(0, .5, (posiciones, dim))}

    def lineal(nombre, sal, ent):
        p[f"{nombre}.weight"], p[f"{nombre}.bias"] = r.normal(0, .5, (sal, ent)), r.normal(0, .3, sal)

    def norma(nombre):
        p[f"{nombre}.weight"], p[f"{nombre}.bias"] = r.normal(1, .1, dim), r.normal(0, .1, dim)

    norma("bert.embeddings.LayerNorm")
    for i in range(capas):
        b = f"bert.encoder.layer.{i}"
        for x in ("self.query", "self.key", "self.value", "output.dense"):
            lineal(f"{b}.attention.{x}", dim, dim)
        norma(f"{b}.attention.output.LayerNorm")
        lineal(f"{b}.intermediate.dense", interna, dim)
        lineal(f"{b}.output.dense", dim, interna)
        norma(f"{b}.output.LayerNorm")
    lineal("bert.pooler.dense", dim, dim)
    lineal("classifier", len(CLASES), dim)
    return {k: v.astype(np.float32) for k, v in p.items()}


def bert_numpy(p, ids, cabezas=2):
    """BertForSequenceClassification escrito con numpy, para una secuencia."""
    gelu = np.vectorize(lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2))))
    lin = lambda n, x: x @ p[f"{n}.weight"].T + p[f"{n}.bias"]

    def norma(n, x):
        return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-12) * p[f"{n}.weight"] + p[f"{n}.bias"]

    e = "bert.embeddings"
    x = p[f"{e}.word_embeddings.weight"][ids] + p[f"{e}.token_type_embeddings.weight"][0] \
        + p[f"{e}.position_embeddings.weight"][:len(ids)]
    x = norma(f"{e}.LayerNorm", x)
    for i in range(CONFIG["num_hidden_layers"]):
        b = f"bert.encoder.layer.{i}"
        q, k, v = (lin(f"{b}.attention.self.{n}", x).reshape(len(ids), cabezas, -1).transpose(1, 0, 2)
                   for n in ("query", "key", "value"))
        a = softmax((q @ k.transpose(0, 2, 1) / math.sqrt(q.shape[-1])).reshape(-1, len(ids))).reshape(cabezas, len(ids), -1)
        x = norma(f"{b}.attention.output.LayerNorm",
                  x + lin(f"{b}.attention.output.dense", (a @ v).transpose(1, 0, 2).reshape(len(ids), -1)))
        x = norma(f"{b}.output.LayerNorm", x + lin(f"{b}.output.dense", gelu(lin(f"{b}.intermediate.dense", x))))
    return lin("classifier", np.tanh(lin("bert.pooler.dense", x[0])))


def test_wordpiece():
    t = WordPiece(VOCAB, max_tokens=8)
    piezas = lambda texto: [VOCAB[i] for i in t.codificar(texto)]
    assert piezas("entregaron citas") == ["[CLS]", "entre", "##gar", "##on", "cita", "##s", "[SEP]"]
    assert piezas("entregaxon la") == ["[CLS]", "[UNK]", "la", "[SEP]"]       # si falta una parte, toda la palabra es [UNK]
    assert piezas("niño'no") == ["[CLS]", "niño", "'", "no", "[SEP]"]         # la pieza más larga y la ñ intacta
    assert piezas("") == ["[CLS]", "[SEP]"]
    assert len(t.codificar("no " * 50)) == 8 and piezas("no " * 50)[-1] == "[SEP]"


@pytest.mark.parametrize("cuantizacion, tolerancia", [("float32", 1e-3), ("int8", 0.25)])
def test_el_modelo_convertido_da_los_mismos_logits(tmp_path, cuantizacion, tolerancia):
    p = pesos_al_azar()
    ruta = convertir(p, CONFIG, VOCAB, CLASES, tmp_path / "m", cuantizacion=cuantizacion, max_tokens=32)
    m = ClasificadorBETO(ruta)
    t = WordPiece(VOCAB, 32)
    esperado = np.vstack([bert_numpy(p, t.codificar(x)) for x in TEXTOS])
    np.testing.assert_allclose(m.logits(TEXTOS, lote=3), esperado, atol=tolerancia)      # con relleno y reordenando
    if cuantizacion == "float32":
        D = pd.DataFrame({"texto_norm": TEXTOS})
        np.testing.assert_allclose(m.predict_proba(D), softmax(esperado), atol=1e-3)
        assert list(m.predict(D)) == [CLASES[i] for i in esperado.argmax(1)]


def test_la_temperatura_cambia_la_confianza_pero_no_la_clase(tmp_path):
    ruta = convertir(pesos_al_azar(), CONFIG, VOCAB, CLASES, tmp_path / "m", max_tokens=32)
    D = pd.DataFrame({"texto_norm": TEXTOS})
    frio, tibio = ClasificadorBETO(ruta), ClasificadorBETO(ruta, temperatura=3)
    assert list(frio.predict(D)) == list(tibio.predict(D))
    assert (tibio.predict_proba(D).max(1) <= frio.predict_proba(D).max(1) + 1e-6).all()


def test_el_joblib_solo_guarda_la_ruta_y_vuelve_a_cargar(tmp_path):
    m = ClasificadorBETO(convertir(pesos_al_azar(), CONFIG, VOCAB, CLASES, tmp_path / "m", max_tokens=32))
    D = pd.DataFrame({"texto_norm": TEXTOS})
    antes = m.predict_proba(D)
    joblib.dump(m, tmp_path / "m.joblib")
    assert (tmp_path / "m.joblib").stat().st_size < 5_000
    np.testing.assert_allclose(joblib.load(tmp_path / "m.joblib").predict_proba(D), antes, atol=1e-6)


def test_convertir_no_modifica_los_pesos_que_recibe(tmp_path):
    """Regresión: la cuantización int8 escribía sobre los arreglos de entrada (en Colab, la memoria del modelo de PyTorch)."""
    p, original = pesos_al_azar(), pesos_al_azar()
    convertir(p, CONFIG, VOCAB, CLASES, tmp_path / "m", cuantizacion="int8")
    for nombre in original:
        np.testing.assert_array_equal(p[nombre], original[nombre], err_msg=nombre)


def test_convertir_rechaza_vocabulario_o_clases_que_no_corresponden(tmp_path):
    with pytest.raises(ValueError):
        convertir(pesos_al_azar(), CONFIG, VOCAB[:-1], CLASES, tmp_path / "a")
    with pytest.raises(ValueError):
        convertir(pesos_al_azar(), CONFIG, VOCAB, CLASES[:2], tmp_path / "b")


def test_el_notebook_05_lleva_una_copia_exacta_de_beto_ct2():
    """Colab clona la rama publicada, que puede no tener este archivo: el notebook lo escribe desde una celda."""
    nb = json.loads((RAIZ / "notebooks" / "05_beto_ct2_colab.ipynb").read_text(encoding="utf-8"))
    celda = next(s for s in ("".join(c["source"]) for c in nb["cells"]) if s.startswith("%%writefile /content/beto_ct2.py"))
    assert celda.split("\n", 1)[1].strip() == (RAIZ / "src" / "beto_ct2.py").read_text(encoding="utf-8").strip()

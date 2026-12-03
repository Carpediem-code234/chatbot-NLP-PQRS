"""Modelo «tabla» (src/tabla_predicciones.py): predicciones de BETO hechas en Colab, usadas dentro del bot."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from app.dialogo import Modelo
from src.config import CLASES, RAIZ
from src.preprocesamiento import normalizar, preparar
from src.tabla_predicciones import (PREDICCIONES, RESUMEN, TablaPredicciones, construir, huella, textos_de_casos)

INSULINA = "No me han entregado la insulina"
PROBS = [0.05, 0.05, 0.8, 0.05, 0.05]          # Reclamo, en el orden de CLASES


class RespaldoFalso:
    """Clasificador con las clases en otro orden (como el orden alfabético de scikit-learn)."""
    classes_ = np.array(sorted(CLASES), dtype=object)

    def predict_proba(self, D):
        return np.tile(np.where(self.classes_ == "Peticion", 0.9, 0.025), (len(D), 1))


def fila(texto):
    return preparar(pd.DataFrame({"texto": [texto]}))


def test_busca_por_texto_normalizado():
    t = TablaPredicciones(CLASES, {normalizar(INSULINA): PROBS})
    assert t.predict(fila("no me han entregado la INSULINA!!"))[0] == "Reclamo"
    np.testing.assert_allclose(t.predict_proba(fila(INSULINA))[0], PROBS)
    assert t.fallos == 0


def test_texto_ausente_usa_el_respaldo_con_sus_clases_reordenadas():
    t = TablaPredicciones(CLASES, {}, respaldo=RespaldoFalso())
    p = t.predict_proba(fila("quiero una cita"))[0]
    assert t.classes_[p.argmax()] == "Peticion" and p.max() == pytest.approx(0.9)
    assert t.fallos == 1


def test_texto_ausente_sin_respaldo_es_un_error():
    with pytest.raises(KeyError):
        TablaPredicciones(CLASES, {}).predict(fila("quiero una cita"))


def test_textos_de_casos_sin_repetir():
    casos = {"mensajes": [{"texto": "hola"}, {"texto": "chao"}],
             "conversaciones": [{"pasos": [{"usuario": "hola"}, {"resolver_tipo": "Queja"}, {"usuario": "1"}]}]}
    assert textos_de_casos(casos) == ["hola", "chao", "1"]


def test_huella_cambia_si_cambia_la_particion():
    d = pd.DataFrame({"split": ["train", "test"], "tipo_pqrs": ["Queja", "Otro"], "intencion": ["a", "b"],
                      "texto_norm": ["uno", "dos"]})
    assert huella(d) == huella(d.iloc[::-1])
    assert huella(d) != huella(d.assign(split=["test", "test"]))


def escribir_salidas(carpeta):
    pred = pd.DataFrame({"texto_norm": [normalizar(INSULINA)], **{f"p_tipo:{c}": [p] for c, p in zip(CLASES, PROBS)},
                         "p_int:medicamento_no_entregado": [0.7], "p_int:solicitar_cita": [0.3]})
    pred.to_csv(carpeta / PREDICCIONES, index=False)
    (carpeta / RESUMEN).write_text(json.dumps({"tau": 0.75, "modelo_hf": "beto"}), encoding="utf-8")


def test_el_comando_construir_da_un_modelo_que_carga_otro_proceso(tmp_path):
    """Regresión: con `python -m` la clase quedaba guardada como __main__.TablaPredicciones y el bot no la cargaba."""
    escribir_salidas(tmp_path)
    salida = tmp_path / "beto_tabla.joblib"
    subprocess.run([sys.executable, "-m", "src.tabla_predicciones", "construir", str(tmp_path), "--salida", str(salida)],
                   cwd=RAIZ, check=True, capture_output=True)
    assert Modelo(salida).predecir(INSULINA)["tipo"] == "Reclamo"


def test_construir_da_un_modelo_que_el_bot_carga(tmp_path):
    escribir_salidas(tmp_path)
    salida = tmp_path / "beto_tabla.joblib"
    construir(tmp_path, salida=salida, respaldo=tmp_path / "no_existe.joblib", textos=tmp_path / "no_existe.csv")

    m = Modelo(salida)
    r = m.predecir(INSULINA)
    assert m.tau == 0.75
    assert (r["tipo"], r["intencion"]) == ("Reclamo", "medicamento_no_entregado")
    assert r["confianza"] == pytest.approx(0.8)


def test_construir_rechaza_clases_de_tipo_desconocidas(tmp_path):
    pd.DataFrame({"texto_norm": ["x"], "p_tipo:Felicitacion": [1.0]}).to_csv(tmp_path / PREDICCIONES, index=False)
    (tmp_path / RESUMEN).write_text(json.dumps({"tau": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError):
        construir(tmp_path, salida=tmp_path / "x.joblib", respaldo=None, textos=tmp_path / "no_existe.csv")

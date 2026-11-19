"""Ajuste de hiperparámetros de M1, M2 y M3 con validación cruzada agrupada por plantilla.

Uso:  python -m src.ajustar

Busca en malla (GridSearchCV, F1-macro) solo sobre el conjunto de entrenamiento, con GroupKFold por
`plantilla_id` para que ninguna plantilla esté a la vez en el pliegue de ajuste y en el de evaluación.
Registra en la bitácora el F1 en train, CV y validación de las mejores configuraciones, de modo que
también quede a la vista la brecha train → validación (sobreajuste).

Salidas:
    results/experimentos.csv                    bitácora de experimentos
    results/figuras/m3_ajuste_hiperparametros.png
Los mejores hiperparámetros se copian a mano a HP_M1 / HP_M2 / HP_M3 en src/config.py.
"""
import json
import time

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.config import RESULTS
from src.datos import cargar_todo
from src.modelos import m0_mayoritaria, m1_baseline, m2_nb, m3_propuesto

MALLAS = {
    "M1": ("E1 malla baseline", m1_baseline,
           {"clf__C": [0.1, 0.3, 1, 3, 10, 30], "tfidf__ngram_range": [(1, 1), (1, 2)]}),
    "M2": ("E2 malla NB", m2_nb, {"clf__alpha": [0.05, 0.1, 0.3, 0.5, 1.0]}),
    "M3": ("E3 malla C × rango n-gramas", m3_propuesto,
           {"clf__estimator__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
            "feats__caracteres__tf__ngram_range": [(2, 4), (2, 5), (3, 5)]}),
}


def _fila(exp, modelo_id, params, cv_f1, m, train, val, seg):
    pv = m.predict(val)
    return {"experimento": exp, "modelo": modelo_id, "hiperparametros": json.dumps(params, ensure_ascii=False),
            "F1_macro_train": round(f1_score(train.tipo_pqrs, m.predict(train), average="macro"), 4),
            "F1_macro_CV": round(cv_f1, 4),
            "F1_macro_val": round(f1_score(val.tipo_pqrs, pv, average="macro"), 4),
            "acc_val": round(accuracy_score(val.tipo_pqrs, pv), 4), "seg_entrenamiento": round(seg, 1)}


def main():
    D = cargar_todo()
    train, val = D["train"], D["val"]
    print(f"train {len(train)} · val {len(val)} · {train.plantilla_id.nunique()} plantillas en train")
    cv = GroupKFold(n_splits=4)

    t0 = time.time()
    m0 = m0_mayoritaria().fit(train, train.tipo_pqrs)
    bitacora = [_fila("E0 clase mayoritaria", "M0", {}, 0.0, m0, train, val, time.time() - t0)]
    resultados = {}
    for modelo_id, (exp, ctor, malla) in MALLAS.items():
        t0 = time.time()
        gs = GridSearchCV(ctor(), malla, scoring="f1_macro", cv=cv, n_jobs=-1, refit=False)
        gs.fit(train, train.tipo_pqrs, groups=train.plantilla_id)
        res = (pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
               .sort_values("mean_test_score", ascending=False).reset_index(drop=True))
        resultados[modelo_id] = res
        print(f"{modelo_id}: {len(res)} configuraciones en {time.time() - t0:.0f} s | "
              f"mejor F1-macro CV = {res.mean_test_score[0]:.3f} con {res.params[0]}")
        for _, r in res.head(3).iterrows():
            t1 = time.time()
            m = clone(ctor()).set_params(**r.params).fit(train, train.tipo_pqrs)
            bitacora.append(_fila(exp, modelo_id, r.params, r.mean_test_score, m, train, val, time.time() - t1))

    bit = pd.DataFrame(bitacora)
    bit.to_csv(RESULTS / "experimentos.csv", index=False)
    print("\nBitácora (results/experimentos.csv):")
    print(bit.drop(columns="experimento").to_string(index=False))

    from src.figuras import fig_ajuste_m3
    fig_ajuste_m3(resultados["M3"])


if __name__ == "__main__":
    main()

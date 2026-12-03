"""Modelo «tabla»: usa en el bot las predicciones que hizo de antemano un modelo externo (BETO, entrenado en Colab).

Sirve para medir BETO de punta a punta con las conversaciones de prueba sin instalar torch ni transformers en este
equipo. La tabla solo cubre los textos de `data/conversaciones_prueba.json` y sus traducciones del wayuunaiki. Un texto
que no esté en la tabla se clasifica con el modelo de respaldo (M3) y queda contado en `fallos`.

NO sirve para atender usuarios reales: ante un mensaje nuevo respondería M3.

Flujo:
    1. python -m src.tabla_predicciones exportar
       → data/beto/textos_conversaciones.csv: cada texto que puede llegar al modelo, ya normalizado
    2. notebooks/04_beto_colab.ipynb en Colab (GPU) → salidas_beto.zip → descomprimir en results/beto/
    3. python -m src.tabla_predicciones construir results/beto
       → models/beto_tabla.joblib (mismo formato que modelo_pqrs_m3.joblib: tipo, intencion, tau)
    4. python -m src.probar_conversaciones --modelo models/beto_tabla.joblib

    python -m src.tabla_predicciones huella     # tamaños y huella de la partición (constante ESPERADO del notebook 04)
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CLASES, MODELO, MODELS, RAIZ
from src.preprocesamiento import preparar

CASOS = RAIZ / "data" / "conversaciones_prueba.json"
TEXTOS = RAIZ / "data" / "beto" / "textos_conversaciones.csv"
PREDICCIONES = "predicciones_conversaciones_beto.csv"
RESUMEN = "resumen_beto.json"
SALIDA = MODELS / "beto_tabla.joblib"

log = logging.getLogger("pqrs-bot.tabla")


class TablaPredicciones:
    """Imita un clasificador de scikit-learn (`classes_`, `predict_proba`, `predict`) buscando el texto normalizado.

    La clave es `texto_norm` porque es la entrada de BETO: dos mensajes con la misma normalización reciben la misma
    predicción, igual que en el modelo real."""

    def __init__(self, clases, tabla: dict, respaldo=None, nombre: str = "externo"):
        self.classes_ = np.asarray(clases, dtype=object)
        self.tabla = {k: np.asarray(v, dtype=float) for k, v in tabla.items()}
        self.respaldo, self.nombre = respaldo, nombre
        self.fallos = 0

    def predict_proba(self, D: pd.DataFrame) -> np.ndarray:
        filas = []
        for i, t in enumerate(D.texto_norm):
            p = self.tabla.get(t)
            filas.append(p if p is not None else self._con_respaldo(D.iloc[[i]], t))
        return np.vstack(filas)

    def predict(self, D: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(D).argmax(1)]

    def _con_respaldo(self, fila: pd.DataFrame, texto: str) -> np.ndarray:
        self.fallos += 1
        if self.respaldo is None:
            raise KeyError(f"«{texto}» no está en la tabla de {self.nombre} y no hay modelo de respaldo")
        log.warning("«%s» no está en la tabla de %s: se clasifica con el respaldo", texto[:60], self.nombre)
        p = dict(zip(map(str, self.respaldo.classes_), self.respaldo.predict_proba(fila)[0]))
        return np.array([p.get(str(c), 0.0) for c in self.classes_])      # mismo orden de clases que la tabla


def huella(d: pd.DataFrame) -> str:
    """Huella de la partición: cambia si cambia un texto normalizado, una etiqueta o el conjunto de un mensaje."""
    filas = sorted(f"{r.split}\t{r.tipo_pqrs}\t{r.intencion}\t{r.texto_norm}" for r in d.itertuples())
    return hashlib.sha256("\n".join(filas).encode()).hexdigest()[:16]


def textos_de_casos(casos: dict) -> list[str]:
    """Todos los textos que escribe el usuario en las pruebas (mensajes sueltos y pasos de conversación), sin repetir."""
    textos = [m["texto"] for m in casos["mensajes"]]
    textos += [p["usuario"] for c in casos["conversaciones"] for p in c["pasos"] if "usuario" in p]
    return list(dict.fromkeys(textos))


def exportar(casos_ruta: Path = CASOS, salida: Path = TEXTOS) -> pd.DataFrame:
    """Guarda cada texto que puede llegar al modelo durante las pruebas: el del usuario y, si el bot lo traduciría
    del wayuunaiki, también la traducción (el bot clasifica `traduccion or texto`)."""
    from app.traductor_wayuu import es_wayuunaiki, obtener, traduccion_util

    casos = json.loads(casos_ruta.read_text(encoding="utf-8"))
    traductor = obtener()
    if traductor is None:
        print("⚠️ Sin traductor wayuunaiki (models/traductor_wayuu/): no se exportan traducciones. Si el bot sí lo "
              "tiene al correr las pruebas, esos mensajes caerán al respaldo.")
    filas = []
    for t in textos_de_casos(casos):
        filas.append({"origen": "usuario", "texto": t})
        if traductor is not None and es_wayuunaiki(t):
            tr = traductor.a_espanol(t)
            if traduccion_util(tr):
                filas.append({"origen": "traduccion", "texto": tr})
    df = preparar(pd.DataFrame(filas))[["origen", "texto", "texto_norm"]]
    salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida, index=False)
    print(f"{len(df)} textos ({(df.origen == 'traduccion').sum()} traducciones) → {df.texto_norm.nunique()} distintos "
          f"tras normalizar · {salida.relative_to(RAIZ) if salida.is_relative_to(RAIZ) else salida}")
    return df


def construir(carpeta: Path, salida: Path = SALIDA, respaldo: Path = MODELO, textos: Path = TEXTOS) -> dict:
    """Arma un .joblib con el formato del bot a partir de las salidas del notebook 04."""
    pred = pd.read_csv(carpeta / PREDICCIONES, keep_default_na=False)
    resumen = json.loads((carpeta / RESUMEN).read_text(encoding="utf-8"))
    col_tipo = [c for c in pred.columns if c.startswith("p_tipo:")]
    col_int = [c for c in pred.columns if c.startswith("p_int:")]
    clases_tipo = [c.split(":", 1)[1] for c in col_tipo]
    if sorted(clases_tipo) != sorted(CLASES):
        raise ValueError(f"Clases de tipo inesperadas en {PREDICCIONES}: {clases_tipo}")

    m3 = joblib.load(respaldo) if respaldo and Path(respaldo).exists() else {}
    claves = pred.texto_norm.tolist()
    art = {
        "tipo": TablaPredicciones(clases_tipo, dict(zip(claves, pred[col_tipo].to_numpy())), m3.get("tipo"), "BETO tipo"),
        "intencion": TablaPredicciones([c.split(":", 1)[1] for c in col_int], dict(zip(claves, pred[col_int].to_numpy())),
                                       m3.get("intencion"), "BETO intención"),
        "tau": float(resumen["tau"]),
        "origen": {k: resumen.get(k) for k in ("fecha", "repositorio", "modelo_hf", "hiperparametros", "temperatura")},
    }
    if textos.exists():
        faltan = set(pd.read_csv(textos, keep_default_na=False).texto_norm) - set(claves)
        print(f"Cobertura: {len(claves)} textos en la tabla; faltan {len(faltan)} de {textos.name}"
              + (f" (irán al respaldo M3): {sorted(faltan)[:5]}" if faltan else ""))
    salida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, salida)
    print(f"τ = {art['tau']:.2f} · guardado en {salida.relative_to(RAIZ) if salida.is_relative_to(RAIZ) else salida}")
    return art


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="accion", required=True)
    sub.add_parser("exportar", help="textos de las conversaciones de prueba para el notebook 04")
    c = sub.add_parser("construir", help="models/beto_tabla.joblib a partir de las salidas del notebook 04")
    c.add_argument("carpeta", type=Path, help="carpeta con predicciones_conversaciones_beto.csv y resumen_beto.json")
    c.add_argument("--salida", type=Path, default=SALIDA)
    sub.add_parser("huella", help="tamaños y huella de la partición principal")
    a = ap.parse_args()
    if a.accion == "exportar":
        exportar()
    elif a.accion == "construir":
        construir(a.carpeta, a.salida)
    else:
        from src.datos import cargar_todo
        D = cargar_todo()
        print(json.dumps({"d": len(D["d"]), "train": len(D["train"]), "val": len(D["val"]), "test": len(D["test"]),
                          "externo": len(D["externo"]), "huella": huella(D["d"])}))


if __name__ == "__main__":
    # Con `python -m` este módulo se llama __main__ y joblib guardaría la clase como __main__.TablaPredicciones, que el
    # bot no puede cargar. Se ejecuta la versión importada para que quede como src.tabla_predicciones.TablaPredicciones.
    from src.tabla_predicciones import main as main_importado
    main_importado()

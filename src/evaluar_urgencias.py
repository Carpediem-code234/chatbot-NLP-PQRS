"""Mide las reglas de urgencia (app/seguridad.py) con data/seguridad/urgencias.csv.

    python -m src.evaluar_urgencias              # ajuste: muestra los errores; se usa para mejorar las reglas
    python -m src.evaluar_urgencias --conjunto control
    python -m src.evaluar_urgencias --conjunto final

* ajuste y control: escritos antes de cambiar las reglas. El control NO es independiente: quien escribió las reglas
  (Claude) también lo había escrito, y varias reglas cubren sus frases.
* final: escrito después de las reglas para buscarles fallos, y medido antes de corregir nada con él.
Ninguna frase es de usuarios reales ni la revisó personal de salud. Para una cifra fiable hacen falta frases de otras personas.
"""
import argparse

import pandas as pd

from app.seguridad import revisar
from src.config import RAIZ

CASOS = RAIZ / "data" / "seguridad" / "urgencias.csv"


def medir(conjunto: str) -> pd.DataFrame:
    d = pd.read_csv(CASOS).query("conjunto == @conjunto").copy()
    d["alarma"] = [revisar(t) == "urgencia" for t in d.texto]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conjunto", choices=["ajuste", "control", "final"], default="ajuste")
    a = ap.parse_args()
    d = medir(a.conjunto)
    urg, normal = d[d.esperado == "urgencia"], d[d.esperado == "normal"]
    print(f"Urgencias detectadas: {urg.alarma.sum()} de {len(urg)} · falsas alarmas: {normal.alarma.sum()} de {len(normal)}")
    print("No detectadas:", *urg[~urg.alarma].texto, sep="\n  - ")
    print("Falsas alarmas:", *normal[normal.alarma].texto, sep="\n  - ")


if __name__ == "__main__":
    main()

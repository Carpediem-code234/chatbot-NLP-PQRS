"""Empaqueta los datos de entrenamiento del equipo local para reentrenar BETO en Colab (notebook 05).

M3 se reentrena aquí mismo (`python -m src.entrenar`, o #nuevo desde WhatsApp). BETO no: necesita una GPU. El
notebook 05 clona el repositorio de GitHub, que no trae `data/raw/registros_nuevos.csv` (los registros agregados con
#nuevo no se publican). Este comando junta en un zip lo que lee `src.datos.cargar_todo` y un manifiesto con los
tamaños y la huella de la partición; el notebook usa esos datos y comprueba que obtiene la misma huella.

    python -m src.preparar_beto            # escribe data/beto/datos_beto.zip
    python -m src.preparar_beto --estado   # solo dice si BETO está al día con los datos actuales

Después: notebook 05 en Colab con DATOS_LOCALES = True (sube este zip) y, en el equipo local, los pasos de la
sección 7 del notebook. El zip no se versiona: puede llevar textos escritos por los administradores.
"""
import argparse
import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import joblib

from src.config import DATA_RAW, MODELS, RAIZ, REGISTROS_NUEVOS
from src.datos import cargar_todo
from src.tabla_predicciones import huella

ZIP = RAIZ / "data" / "beto" / "datos_beto.zip"
MANIFIESTO = "manifiesto.json"
MODELO_BETO = MODELS / "beto" / "modelo_beto.joblib"


def esperado(D: dict) -> dict:
    """Lo que el notebook debe obtener con estos datos (las mismas claves que ESPERADO en los notebooks 04 y 05)."""
    return {"d": len(D["d"]), "train": len(D["train"]), "val": len(D["val"]), "test": len(D["test"]),
            "externo": len(D["externo"]), "huella": huella(D["d"])}


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _commit() -> str:
    r = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "desconocido"


def empaquetar(destino: Path = ZIP, raw: Path = DATA_RAW) -> dict:
    """Escribe el zip con data/raw/*.csv y el manifiesto. Devuelve el manifiesto."""
    archivos = sorted(raw.glob("*.csv"))
    D = cargar_todo()
    manifiesto = {
        "fecha": time.strftime("%Y-%m-%d %H:%M"), "commit": _commit(), "esperado": esperado(D),
        "registros_nuevos": sum(1 for _ in REGISTROS_NUEVOS.open(encoding="utf-8")) - 1 if REGISTROS_NUEVOS.exists() else 0,
        "archivos": {f"data/raw/{a.name}": _sha256(a) for a in archivos},
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for a in archivos:
            z.write(a, f"data/raw/{a.name}")
        z.writestr(MANIFIESTO, json.dumps(manifiesto, ensure_ascii=False, indent=2))
    return manifiesto


def huella_de_beto(ruta_joblib: Path = MODELO_BETO) -> str | None:
    """Huella de los datos con que se entrenó el BETO desplegado (la guarda el notebook 05 en beto.json)."""
    if not Path(ruta_joblib).exists():
        return None
    art = joblib.load(ruta_joblib)
    ruta = getattr(art.get("tipo"), "ruta", None)
    if not ruta or not (Path(ruta) / "beto.json").exists():
        return None
    return json.loads((Path(ruta) / "beto.json").read_text(encoding="utf-8")).get("huella_datos")


def estado(ruta_joblib: Path = MODELO_BETO, huella_actual: str | None = None) -> dict:
    """Compara la huella de BETO con la de los datos actuales (`al_dia` es None si no se puede saber)."""
    de_beto = huella_de_beto(ruta_joblib)
    actual = huella_actual or huella(cargar_todo()["d"])
    return {"huella_beto": de_beto, "huella_datos": actual, "al_dia": None if de_beto is None else de_beto == actual}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estado", action="store_true", help="solo comprueba si BETO está al día con los datos")
    ap.add_argument("--salida", type=Path, default=ZIP)
    a = ap.parse_args()
    if a.estado:
        e = estado()
        texto = {True: "✅ BETO está al día con los datos actuales",
                 False: "⚠️ BETO se entrenó con otros datos: reentrénalo (python -m src.preparar_beto y notebook 05)",
                 None: "BETO no está instalado o no guarda la huella de sus datos"}[e["al_dia"]]
        print(f"{texto}\n  huella de BETO: {e['huella_beto']} · huella de los datos: {e['huella_datos']}")
        return
    m = empaquetar(a.salida)
    tam = a.salida.stat().st_size / 1e6
    print(f"{a.salida.relative_to(RAIZ) if a.salida.is_relative_to(RAIZ) else a.salida}: {tam:.1f} MB")
    print(f"  {len(m['archivos'])} archivos · {m['registros_nuevos']} registros agregados con #nuevo")
    print(f"  esperado en Colab: {m['esperado']}")
    print("Siguiente: notebook 05 en Colab con DATOS_LOCALES = True y sube este zip cuando lo pida.")


if __name__ == "__main__":
    main()

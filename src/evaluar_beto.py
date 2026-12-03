"""Comprueba y mide en este equipo los modelos BETO que convierte notebooks/05_beto_ct2_colab.ipynb.

    mkdir -p models/beto && unzip -o ~/Descargas/beto_ct2.zip -d models/beto
    python -m src.evaluar_beto
    python -m src.probar_conversaciones --modelo models/beto/modelo_beto.joblib
    python -m src.evaluar_beto --descartes      # ¿qué PQRS descarta el bot como Otro? (data/beto/frases_descarte.csv)

1. Fidelidad: mismos tokens y mismas predicciones que PyTorch (referencia calculada en Colab). Se repite aquí porque la
   aritmética de 8 bits depende del procesador.
2. Latencia por mensaje (preparar + tipo + intención, como `app.dialogo.Modelo`) con 1, 2 y 4 hilos, y de M3 como
   comparación.
3. Memoria de los dos modelos y, si está instalado, del traductor wayuu (el bot los carga a la vez).
4. Arma models/beto/modelo_beto.joblib (tipo, intencion, tau), que guarda la ruta absoluta de los modelos: si se mueve
   la carpeta del proyecto hay que volver a ejecutar este comando.

NO cambia el modelo desplegado: el bot sigue usando M3 (MODELO_PATH).
"""
import argparse
import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.beto_ct2 import ClasificadorBETO, softmax
from src.config import MODELO, MODELS, RAIZ, RESULTS

CARPETA = MODELS / "beto"
SALIDA = RESULTS / "beto" / "medicion_local.json"
FRASES = RAIZ / "data" / "beto" / "frases_descarte.csv"
TAREAS = ("tipo", "intencion")

# Criterios fijados antes de medir (los mismos del notebook 05, y el 3 del notebook 04)
MINIMO_MISMA_CLASE = 0.99
MAXIMO_CAMBIO_DECISION = 0.01
MAXIMO_P95_MS = 300


def fidelidad(modelo: ClasificadorBETO, textos: list[str], logits_ref: np.ndarray, tokens_ref: list[list[int]],
              tau: float) -> dict:
    """Compara con PyTorch usando la confianza calibrada, que es la que ve la regla R2."""
    tokenizador = modelo.cargar()[0]
    p = softmax(logits_ref / modelo.temperatura)
    q = softmax(modelo.logits(textos) / modelo.temperatura)
    r = {"textos": len(textos),
         "mismos_tokens": float(np.mean([tokenizador.codificar(t) == ids for t, ids in zip(textos, tokens_ref)])),
         "misma_clase": float((p.argmax(1) == q.argmax(1)).mean()),
         "cambia_decision": float(((p.max(1) >= tau) != (q.max(1) >= tau)).mean()),
         "dif_prob_max": float(np.abs(p - q).max())}
    r["cumple"] = (r["mismos_tokens"] == 1 and r["misma_clase"] >= MINIMO_MISMA_CLASE
                   and r["cambia_decision"] <= MAXIMO_CAMBIO_DECISION)
    return r


def latencia(predecir, textos: list[str], calentar: int = 5) -> dict:
    """Milisegundos por mensaje, de uno en uno como los recibe el bot."""
    for t in textos[:calentar]:
        predecir(t)
    ms = []
    for t in textos:
        t0 = time.perf_counter()
        predecir(t)
        ms.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "max_ms": round(max(ms), 1)}


def memoria_mb() -> float:
    """Memoria física del proceso (Linux)."""
    for linea in Path("/proc/self/status").read_text().splitlines():
        if linea.startswith("VmRSS"):
            return int(linea.split()[1]) / 1024
    return float("nan")


def armar(carpeta: Path, resumen: dict, hilos: int = 0) -> dict:
    """Artefacto con el formato que lee `app.dialogo.Modelo`."""
    return {**{t: ClasificadorBETO((carpeta / t).resolve(), resumen["temperatura"][t], hilos) for t in TAREAS},
            "tau": float(resumen["tau"]),
            "origen": {k: resumen.get(k) for k in ("fecha", "repositorio", "cuantizacion")}}


def mensajes_para_medir(carpeta: Path, n: int) -> list[str]:
    textos = pd.read_csv(carpeta / "referencia_textos.csv", keep_default_na=False)
    conv = textos[textos.conjunto != "dataset"].texto_norm
    return [t for t in conv if t][:n]


def evaluar(carpeta: Path = CARPETA, salida: Path = SALIDA, hilos=(1, 2, 4), n: int = 150, con_traductor: bool = True) -> dict:
    from app.dialogo import Modelo

    faltan = [f for f in ("tipo/model.bin", "intencion/model.bin", "referencia.npz", "referencia_textos.csv",
                          "resumen_conversion.json") if not (carpeta / f).exists()]
    if faltan:
        raise SystemExit(f"Faltan archivos en {carpeta}: {', '.join(faltan)}\nDescomprime ahí beto_ct2.zip "
                         "(notebooks/05_beto_ct2_colab.ipynb).")
    resumen = json.loads((carpeta / "resumen_conversion.json").read_text(encoding="utf-8"))
    textos = pd.read_csv(carpeta / "referencia_textos.csv", keep_default_na=False).texto_norm.tolist()
    ref = np.load(carpeta / "referencia.npz")
    tokens = [json.loads(str(t)) for t in ref["tokens"]]
    informe = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "nucleos": os.cpu_count(), "conversion": resumen}

    print(f"1. Fidelidad a PyTorch ({resumen['cuantizacion']}, {len(textos)} textos)")
    antes = memoria_mb()
    art = armar(carpeta, resumen)
    informe["fidelidad"] = {t: fidelidad(art[t], textos, ref[t], tokens, art["tau"]) for t in TAREAS}
    for t, r in informe["fidelidad"].items():
        print(f"   {'✅' if r['cumple'] else '❌'} {t}: mismos tokens {r['mismos_tokens']:.1%} · misma clase {r['misma_clase']:.1%}"
              f" · cambia la decisión {r['cambia_decision']:.1%} · diferencia máxima de probabilidad {r['dif_prob_max']:.3f}")
    del art
    gc.collect()

    print("2. Latencia por mensaje (preparar + tipo + intención)")
    mensajes = mensajes_para_medir(carpeta, n)
    ruta = carpeta / "modelo_beto.joblib"
    informe["latencia"] = {}
    for h in hilos:
        joblib.dump(armar(carpeta, resumen, h), ruta)
        modelo = Modelo(ruta)
        informe["latencia"][f"BETO {h} hilos"] = r = latencia(modelo.predecir, mensajes)
        informe.setdefault("memoria_mb", {"beto_tipo_e_intencion": round(memoria_mb() - antes)})
        print(f"   BETO, {h} hilos: mediana {r['p50_ms']} ms · p95 {r['p95_ms']} ms · máximo {r['max_ms']} ms")
        del modelo
        gc.collect()
    if MODELO.exists():
        informe["latencia"]["M3"] = r = latencia(Modelo(MODELO).predecir, mensajes)
        print(f"   M3: mediana {r['p50_ms']} ms · p95 {r['p95_ms']} ms · máximo {r['max_ms']} ms")
    mejor = min(hilos, key=lambda h: informe["latencia"][f"BETO {h} hilos"]["p95_ms"])
    joblib.dump(armar(carpeta, resumen, mejor), ruta)

    print("3. Memoria")
    print(f"   BETO (tipo + intención): {informe['memoria_mb']['beto_tipo_e_intencion']} MB")
    if con_traductor:
        from app.traductor_wayuu import obtener
        modelo = Modelo(ruta)
        modelo.predecir("hola")
        if obtener() is not None:
            obtener().a_espanol("jamaya pia")
            informe["memoria_mb"]["proceso_con_traductor_wayuu"] = round(memoria_mb())
            print(f"   Proceso completo con el traductor wayuu cargado: {informe['memoria_mb']['proceso_con_traductor_wayuu']} MB")

    r = informe["latencia"][f"BETO {mejor} hilos"]
    informe["criterio_3"] = {"maximo_p95_ms": MAXIMO_P95_MS, "hilos": mejor, **r, "cumple": r["p95_ms"] < MAXIMO_P95_MS}
    informe["fiel"] = all(x["cumple"] for x in informe["fidelidad"].values())
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nCriterio 3 (p95 < {MAXIMO_P95_MS} ms): {'✅ cumple' if informe['criterio_3']['cumple'] else '❌ no cumple'} "
          f"con {mejor} hilos · Fidelidad: {'✅' if informe['fiel'] else '❌ no uses estos modelos'}")
    print(f"Guardado en {salida} y {ruta}\nEl bot sigue con M3. Siguiente paso:\n"
          "   python -m src.probar_conversaciones --modelo models/beto/modelo_beto.joblib")
    return informe


def descartes(ruta: Path = CARPETA / "modelo_beto.joblib", frases: Path = FRASES) -> pd.DataFrame:
    """Frases nuevas (ni de entrenamiento ni de las conversaciones de prueba): cuántas PQRS descarta cada modelo y cuántos
    mensajes que sí son Otro terminan en el menú. `BETO + M3` es lo que usa el bot (app.modelo.ModeloConRespaldo)."""
    from app.modelo import Modelo, ModeloConRespaldo

    d = pd.read_csv(frases)
    beto, m3 = Modelo(ruta), Modelo(MODELO)
    for nombre, m in {"M3": m3, "BETO": beto, "BETO + M3": ModeloConRespaldo(beto, m3)}.items():
        pred = [m.predecir(t) for t in d.texto]
        d[nombre] = ["menu" if p["duda"] else p["tipo"] for p in pred]
        pqrs, otro = d[d.esperado == "pqrs"], d[d.esperado == "otro"]
        print(f"{nombre:10} PQRS: {(pqrs[nombre] == pqrs.clase).sum()} de {len(pqrs)} con el tipo correcto, "
              f"{(pqrs[nombre] == 'menu').sum()} al menú, {(pqrs[nombre] == 'Otro').sum()} descartadas · "
              f"Otro: {(otro[nombre] == 'menu').sum()} de {len(otro)} al menú")
    print("\nPQRS que el bot descarta:", d[(d.esperado == "pqrs") & (d["BETO + M3"] == "Otro")].texto.tolist())
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", type=Path, default=CARPETA)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    ap.add_argument("--sin-traductor", action="store_true", help="no cargar el traductor wayuu al medir la memoria")
    ap.add_argument("--descartes", action="store_true", help="solo medir las frases de data/beto/frases_descarte.csv")
    a = ap.parse_args()
    if a.descartes:
        descartes(a.carpeta / "modelo_beto.joblib")
        return
    evaluar(a.carpeta, a.salida, con_traductor=not a.sin_traductor)


if __name__ == "__main__":
    main()

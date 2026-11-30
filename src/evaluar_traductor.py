"""¿Entiende mejor el bot las PQRS en wayuunaiki con el traductor que solo con el glosario?

Como no hay PQRS escritas por hablantes, se usa una APROXIMACIÓN: los mensajes de data/conversaciones_prueba.json
se traducen al wayuunaiki con el mismo modelo (español → wayuunaiki) y ese texto se clasifica de dos formas:
  · glosario:  como hace el bot sin traductor (traducción palabra por palabra dentro de la normalización);
  · traductor: wayuunaiki → español con el modelo y luego el clasificador.
El español original sirve de referencia. El wayuunaiki generado por la máquina no es el de un hablante: esto
compara las dos estrategias, no mide la precisión con usuarios reales.

Uso:  python -m src.evaluar_traductor
"""
import json
import logging
import time
from datetime import datetime

import pandas as pd

from app import traductor_wayuu as TW
from app.dialogo import Modelo
from src.config import MODELO, RAIZ, RESULTS

CASOS = RAIZ / "data" / "conversaciones_prueba.json"
SALIDA = RESULTS / "traductor"


def por_lotes(tr, textos, src, tgt, lote=16):
    out = []
    for i in range(0, len(textos), lote):
        out += tr.traducir(textos[i:i + lote], src, tgt)
    return out


def main():
    logging.disable(logging.INFO)
    tr = TW.obtener()
    if tr is None:
        raise SystemExit("El traductor no está instalado en models/traductor_wayuu/ (ver notebooks/03_traductor_wayuu_colab.ipynb)")
    modelo = Modelo(MODELO)
    casos = [m for m in json.loads(CASOS.read_text(encoding="utf-8"))["mensajes"] if m["tipo"]]
    esp = [m["texto"] for m in casos]
    t0 = time.time()
    way = por_lotes(tr, esp, TW.ESP, TW.WAY)
    vuelta = por_lotes(tr, way, TW.WAY, TW.ESP)
    segundos = time.time() - t0

    filas = []
    for m, w, v in zip(casos, way, vuelta):
        fila = {"id": m["id"], "tipo_real": m["tipo"], "espanol": m["texto"], "wayuu_maquina": w,
                "detectado_como_wayuu": TW.es_wayuunaiki(w), "traduccion_al_espanol": v}
        for nombre, texto in (("espanol", m["texto"]), ("glosario", w), ("traductor", v)):
            p = modelo.predecir(texto)
            fila[f"{nombre}_tipo"], fila[f"{nombre}_conf"] = p["tipo"], round(p["confianza"], 3)
        filas.append(fila)
    d = pd.DataFrame(filas)

    def resumen(nombre):
        ok = d[f"{nombre}_tipo"] == d.tipo_real
        decide = d[f"{nombre}_conf"] >= modelo.tau
        return {"exactitud": round(ok.mean(), 3), "decide_sin_menu": round(decide.mean(), 3),
                "exactitud_al_decidir": round((ok & decide).sum() / max(1, decide.sum()), 3)}

    r = {"fecha": datetime.now().isoformat(timespec="minutes"), "n": len(d), "tau": modelo.tau,
         "segundos_traduccion": round(segundos), "detectado_como_wayuu": round(d.detectado_como_wayuu.mean(), 3),
         "espanol_original": resumen("espanol"), "wayuu_con_glosario": resumen("glosario"),
         "wayuu_con_traductor": resumen("traductor")}
    SALIDA.mkdir(parents=True, exist_ok=True)
    marca = f"{datetime.now():%Y%m%d-%H%M}"
    d.to_csv(SALIDA / f"pqrs_wayuu_{marca}.csv", index=False)
    (SALIDA / f"resumen_{marca}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    print("\nEjemplos:")
    for x in d.sample(6, random_state=3).itertuples():
        print(f"- {x.espanol}\n  → wayuu: {x.wayuu_maquina}\n  → vuelta: {x.traduccion_al_espanol}\n"
              f"  tipo real {x.tipo_real} · glosario {x.glosario_tipo} ({x.glosario_conf}) · traductor {x.traductor_tipo} ({x.traductor_conf})")
    print(f"\nGuardado en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()

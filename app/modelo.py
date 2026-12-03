"""Modelos de clasificación que usa el bot.

* `Modelo`: un .joblib con {"tipo", "intencion", "tau"}. Sirve para M3 y para BETO (models/beto/modelo_beto.joblib).
* `ModeloConRespaldo`: un modelo principal (BETO) con M3 detrás. M3 responde si el principal falla, y además se consulta
  antes de descartar un mensaje como Otro, porque BETO casi nunca duda.
* `cargar_modelo`: lo que usa el servicio. Con MODELO_PATH sin definir, el bot usa M3 solo, como siempre.
"""
import logging
import threading
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELO
from src.preprocesamiento import preparar

log = logging.getLogger("pqrs-bot")


class Modelo:
    def __init__(self, ruta):
        self.ruta = Path(ruta)
        art = joblib.load(ruta)
        self.m_tipo, self.m_int, self.tau = art["tipo"], art["intencion"], float(art["tau"])

    @property
    def nombre(self) -> str:
        return self.ruta.stem

    @property
    def reentrenable(self) -> bool:
        """`python -m src.entrenar` (y por tanto #nuevo) solo actualiza el archivo de M3."""
        return self.ruta.resolve() == MODELO.resolve()

    def predecir(self, texto: str) -> dict:
        """`duda` es la regla R2: con confianza < τ se pregunta en vez de adivinar."""
        fila = preparar(pd.DataFrame({"texto": [texto]}))
        p = self.m_tipo.predict_proba(fila)[0]
        conf = float(p.max())
        return {"tipo": str(self.m_tipo.classes_[p.argmax()]), "confianza": conf,
                "intencion": str(self.m_int.predict(fila)[0]),
                "probabilidades": {str(c): round(float(v), 3) for c, v in zip(self.m_tipo.classes_, p)},
                "duda": conf < self.tau, "tau": self.tau, "modelo": self.nombre}

    def recargar(self):
        """El modelo tras un reentrenamiento, leído otra vez del disco."""
        return Modelo(self.ruta)


class ModeloConRespaldo:
    reentrenable = False

    def __init__(self, principal: Modelo, respaldo: Modelo):
        self.principal, self.respaldo = principal, respaldo
        self.m_tipo, self.m_int, self.tau = principal.m_tipo, principal.m_int, principal.tau

    @property
    def nombre(self) -> str:
        return f"{self.principal.nombre} (respaldo: {self.respaldo.nombre})"

    def predecir(self, texto: str) -> dict:
        try:
            pred = self.principal.predecir(texto)
        except Exception:
            log.exception("Falló %s: responde %s", self.principal.nombre, self.respaldo.nombre)
            return self.respaldo.predecir(texto)
        # Descartar una PQRS es peor que preguntar de más: si va a descartar el mensaje, M3 también debe verlo como Otro
        # y sin dudar. Un saludo no se descarta: recibe el menú principal.
        if pred["tipo"] == "Otro" and not pred["duda"] and pred["intencion"] != "saludo":
            otra = self.respaldo.predecir(texto)
            if otra["tipo"] != "Otro" or otra["duda"]:
                pred.update(duda=True, discrepa=otra["tipo"])
        return pred

    def recargar(self):
        return ModeloConRespaldo(self.principal, self.respaldo.recargar())


def cargar_modelo(ruta, ruta_respaldo=MODELO):
    """Carga el modelo configurado. Si no es M3, le pone M3 de respaldo; si no se puede usar, deja M3 solo."""
    ruta, ruta_respaldo = Path(ruta), Path(ruta_respaldo)
    hay_respaldo = ruta_respaldo.exists() and ruta.resolve() != ruta_respaldo.resolve()
    try:
        principal = Modelo(ruta)
        principal.predecir("hola")          # BETO lee sus pesos con la primera predicción: si faltan, se sabe aquí
    except Exception as e:
        if not hay_respaldo:
            raise
        log.error("No se pudo cargar %s (%s: %s). El bot usa %s.", ruta, type(e).__name__, e, ruta_respaldo.name)
        return Modelo(ruta_respaldo)
    revisar_huella(principal)
    return ModeloConRespaldo(principal, Modelo(ruta_respaldo)) if hay_respaldo else principal


def revisar_huella(modelo: Modelo, en_segundo_plano: bool = True):
    """Avisa en el log si BETO se entrenó con otros datos (p. ej. tras agregar registros con #nuevo).

    Solo aplica a BETO, que guarda en beto.json la huella de sus datos. Cargar los datos tarda unos segundos: por eso
    corre en un hilo aparte y no retrasa el arranque. Devuelve el estado cuando corre en primer plano (pruebas)."""
    carpeta = getattr(modelo.m_tipo, "ruta", None)
    if not carpeta or not (Path(carpeta) / "beto.json").exists():
        return None

    def revisar():
        from src.preparar_beto import estado
        try:
            e = estado(modelo.ruta)
        except Exception as ex:                       # un aviso nunca debe tumbar el bot
            log.warning("No se pudo comparar BETO con los datos actuales: %s", ex)
            return None
        if e["al_dia"] is False:
            log.warning("BETO se entrenó con otros datos (huella %s; los actuales: %s). Para ponerlo al día: "
                        "python -m src.preparar_beto y el notebook 05 en Colab.", e["huella_beto"], e["huella_datos"])
        return e

    if en_segundo_plano:
        threading.Thread(target=revisar, name="huella-beto", daemon=True).start()
        return None
    return revisar()

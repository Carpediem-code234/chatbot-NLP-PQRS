"""Traductor wayuunaiki ↔ español para entender mensajes escritos en wayuunaiki.

Modelo: NLLB-200 (600M) ajustado para wayuunaiki por el grupo de la Universidad de los Andes, convertido a
CTranslate2 int8 (notebooks/03_traductor_wayuu_colab.ipynb). Se ejecuta en CPU con ~1 GB de RAM.

    Prieto, J., Martinez, C., Robles, M., Moreno, A., Palacios, S. y Manrique, R. (2024). Translation systems for
    low-resource Colombian Indigenous languages, a first step towards cultural preservation. AmericasNLP 2024,
    pp. 7-14. https://colombialanguages.virtual.uniandes.edu.co/resources/

Es OPCIONAL: si no están el modelo (models/traductor_wayuu/) o las librerías (ctranslate2, sentencepiece,
sacremoses), `obtener()` devuelve None y el bot sigue usando el glosario palabra por palabra.

Uso en el bot: solo para ENTENDER (wayuunaiki → español antes de clasificar). Las respuestas del bot no se
traducen con este modelo: deben escribirlas y validarlas hablantes (app/mensajes_wayuu.py).
"""
import logging
import os
import re
import sys
import threading
import unicodedata
from pathlib import Path

from src.config import MODELS
from src.preprocesamiento import ABREVIATURAS, CORRECCIONES

log = logging.getLogger("pqrs-bot")
RUTA = Path(os.getenv("TRADUCTOR_WAYUU_DIR", str(MODELS / "traductor_wayuu")))
ESP, WAY = "spa_Latn", "way_Latn"


class TraductorWayuu:
    def __init__(self, ruta: Path = RUTA, hilos: int | None = None):
        import ctranslate2
        import sentencepiece as spm
        from sacremoses import MosesPunctNormalizer

        ruta = Path(ruta)
        self.traductor = ctranslate2.Translator(str(ruta), device="cpu", compute_type="int8",
                                                intra_threads=hilos or min(4, os.cpu_count() or 1))
        self.sp = spm.SentencePieceProcessor(model_file=str(ruta / "sentencepiece.bpe.model"))
        self._verificar_vocabulario(ruta)
        # Mismo preprocesamiento que en el entrenamiento (adaptado de Stopes, equipo NLLB)
        self._mpn = MosesPunctNormalizer(lang="es")
        self._mpn.substitutions = [(re.compile(r), s) for r, s in self._mpn.substitutions]
        self._no_imprimibles = {ord(c): " " for c in (chr(i) for i in range(sys.maxunicode + 1))
                                if unicodedata.category(c) in {"Cc", "Cf", "Cs", "Co", "Cn"}}
        self._candado = threading.Lock()

    def _verificar_vocabulario(self, ruta: Path):
        """Con el vocabulario corrido el modelo traduce basura sin dar error: mejor no usarlo (src/reparar_traductor.py)."""
        import json
        vocab = json.load(open(ruta / "shared_vocabulary.json", encoding="utf-8"))
        n = self.sp.get_piece_size()
        muestra = [4, 5, 1000, 100000, 256001, n]
        if (vocab[:4] != ["<s>", "<pad>", "</s>", "<unk>"] or vocab[n + 203] != "way_Latn"
                or any(vocab[i] != self.sp.id_to_piece(i - 1) for i in muestra)):
            raise ValueError("vocabulario desalineado con el tokenizador: ejecuta python -m src.reparar_traductor")

    def _preproc(self, texto: str) -> str:
        return unicodedata.normalize("NFKC", self._mpn.normalize(texto).translate(self._no_imprimibles))

    def traducir(self, textos: list[str], origen: str = WAY, destino: str = ESP, beam: int = 4) -> list[str]:
        fuente = [[origen] + self.sp.encode(self._preproc(t), out_type=str) + ["</s>"] for t in textos]
        with self._candado:
            res = self.traductor.translate_batch(fuente, target_prefix=[[destino]] * len(fuente), beam_size=beam,
                                                 max_decoding_length=256)
        return [self.sp.decode(r.hypotheses[0][1:]) for r in res]

    def a_espanol(self, texto: str) -> str:
        return self.traducir([texto])[0]


# ── ¿Está el mensaje en wayuunaiki? ──────────────────────────────────────────────────────────────
# Calibrado con el test del corpus de Uniandes (2026-11-30): con 3 o más palabras y menos del 15 % de palabras
# funcionales del español, detecta el 99,2 % de las oraciones en wayuunaiki y ninguna de las 92 PQRS en español ni
# de los 7 mensajes mezclados de data/conversaciones_prueba.json, ni español con errores ("KIERO SITA PAL DOTOR").
# Se mira el texto ORIGINAL: la normalización del
# bot ya traduce palabras con el glosario y convierte "tü" (artículo wayuu) en "tu".
FUNCIONALES_ES = set("""de la que el en y a los se del las un por con no una su para es al lo como mas pero sus le ya o
me mi porque muy sin sobre tambien fue ha si yo hay esta este esto eso nos te tu pa quiero necesito tengo dieron estoy
fui hace han""".split())


def _palabras(texto: str) -> list[str]:
    t = unicodedata.normalize("NFD", texto.lower())
    t = unicodedata.normalize("NFC", "".join(c for c in t if unicodedata.category(c) != "Mn" or c == "\u0308"))
    return re.findall(r"[a-zñü']+", t)                   # sin tildes, pero conserva la diéresis (ü)


# Español escrito con errores ("KIERO SITA PAL DOTOR") no tiene palabras funcionales bien escritas: las
# abreviaturas y los errores frecuentes que ya corrige el bot cuentan también como señal de español.
_ESPANOL = FUNCIONALES_ES | set(ABREVIATURAS) | set(CORRECCIONES)


def es_wayuunaiki(texto: str) -> bool:
    """True si el mensaje está escrito en wayuunaiki (no solo con palabras sueltas dentro de una frase en español)."""
    p = _palabras(texto)
    return len(p) >= 3 and sum(w in _ESPANOL for w in p) / len(p) < 0.15


def traduccion_util(traduccion: str | None) -> bool:
    """Descarta salidas degeneradas del traductor (la misma palabra repetida, p. ej. "PASIVA PASIVA LA PASIVA ...")."""
    if not traduccion or not traduccion.strip():
        return False
    p = traduccion.lower().split()
    from collections import Counter
    return len(p) < 6 or Counter(p).most_common(1)[0][1] / len(p) <= 0.4


_instancia: TraductorWayuu | None = None
_intentado = False


def obtener() -> TraductorWayuu | None:
    """Carga el traductor una sola vez; None si no está disponible (el bot sigue con el glosario)."""
    global _instancia, _intentado
    if not _intentado:
        _intentado = True
        if not (RUTA / "model.bin").exists() or not (RUTA / "sentencepiece.bpe.model").exists():
            log.info("Traductor wayuunaiki no instalado (%s): se usa solo el glosario", RUTA)
        else:
            try:
                _instancia = TraductorWayuu(RUTA)
                log.info("Traductor wayuunaiki cargado desde %s", RUTA)
            except Exception as e:                       # librerías ausentes o modelo dañado
                log.warning("No se pudo cargar el traductor wayuunaiki (%s): se usa solo el glosario", e)
    return _instancia

"""BETO ajustado (clasificador) en formato CTranslate2 int8, para usarlo en CPU sin torch ni transformers.

Este archivo solo depende de numpy y ctranslate2, y hace las dos mitades del trabajo:

* `convertir(...)`: recibe los pesos de un BertForSequenceClassification como arreglos de numpy y escribe el modelo en
  formato CTranslate2. La ejecuta el notebook 05 en Colab, que lleva una copia exacta de este archivo (lo comprueba
  tests/test_beto_ct2.py).
* `ClasificadorBETO`: lo carga en el equipo del bot con la interfaz de scikit-learn (`classes_`, `predict_proba`,
  `predict`), así que encaja en el .joblib que lee `app.dialogo.Modelo`.

Carpeta de cada modelo (models/beto/tipo y models/beto/intencion):
    model.bin, config.json, vocabulary.json   codificador en CTranslate2
    vocab.txt                                 vocabulario WordPiece, en el orden de los identificadores
    cabeza.npz                                última capa (pesos y sesgos): CTranslate2 solo ejecuta el codificador
    beto.json                                 clases, longitud máxima y procedencia
"""
import json
import unicodedata
from pathlib import Path

import numpy as np

ESPECIALES = {"pad": "[PAD]", "unk": "[UNK]", "cls": "[CLS]", "sep": "[SEP]"}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _es_puntuacion(c: str) -> bool:
    n = ord(c)
    return 33 <= n <= 47 or 58 <= n <= 64 or 91 <= n <= 96 or 123 <= n <= 126 or unicodedata.category(c).startswith("P")


class WordPiece:
    """Tokenizador de BETO: separa por espacios y puntuación y parte cada palabra en las piezas más largas del
    vocabulario. No cambia mayúsculas ni tildes (BETO es «cased»; `texto_norm` ya llega normalizado)."""

    def __init__(self, vocabulario: list[str], max_tokens: int = 128):
        self.id = {t: i for i, t in enumerate(vocabulario)}
        self.unk, self.cls, self.sep = (self.id[ESPECIALES[k]] for k in ("unk", "cls", "sep"))
        self.max_tokens = max_tokens

    @staticmethod
    def palabras(texto: str) -> list[str]:
        salida = []
        for palabra in texto.split():
            actual = ""
            for c in palabra:
                if _es_puntuacion(c):
                    if actual:
                        salida.append(actual)
                    salida.append(c)
                    actual = ""
                else:
                    actual += c
            if actual:
                salida.append(actual)
        return salida

    def _piezas(self, palabra: str) -> list[int]:
        if len(palabra) > 100:
            return [self.unk]
        ids, inicio = [], 0
        while inicio < len(palabra):
            for fin in range(len(palabra), inicio, -1):
                pieza = self.id.get(("##" if inicio else "") + palabra[inicio:fin])
                if pieza is not None:
                    ids.append(pieza)
                    inicio = fin
                    break
            else:
                return [self.unk]                      # una parte no está en el vocabulario: toda la palabra es [UNK]
        return ids

    def codificar(self, texto: str) -> list[int]:
        ids = [i for p in self.palabras(texto) for i in self._piezas(p)]
        return [self.cls] + ids[:self.max_tokens - 2] + [self.sep]


def convertir(pesos: dict, config: dict, vocabulario: list[str], clases: list[str], destino, cuantizacion="int8",
              max_tokens: int = 128, extra: dict | None = None) -> Path:
    """Escribe en `destino` un BertForSequenceClassification.

    `pesos` usa los nombres de PyTorch (bert.encoder.layer.0...) y `config`, los de config.json de Hugging Face."""
    from ctranslate2.converters.converter import Converter
    from ctranslate2.specs import common_spec, transformer_spec

    if config["hidden_act"] != "gelu" or config.get("position_embedding_type", "absolute") != "absolute":
        raise ValueError("Solo se soporta BERT con activación gelu y posiciones absolutas")
    if len(vocabulario) != config["vocab_size"]:
        raise ValueError(f"El vocabulario tiene {len(vocabulario)} piezas y el modelo espera {config['vocab_size']}")
    if pesos["classifier.weight"].shape[0] != len(clases):
        raise ValueError(f"El modelo tiene {pesos['classifier.weight'].shape[0]} salidas y hay {len(clases)} clases")

    def w(nombre):      # copia: la cuantización modifica los arreglos, y los de PyTorch comparten memoria con el modelo
        return np.array(pesos[nombre], dtype=np.float32, order="C", copy=True)

    def lineal(spec, nombre):
        spec.weight, spec.bias = w(f"{nombre}.weight"), w(f"{nombre}.bias")

    def norma(spec, nombre):
        spec.gamma, spec.beta = w(f"{nombre}.weight"), w(f"{nombre}.bias")

    codificador = transformer_spec.TransformerEncoderSpec(
        config["num_hidden_layers"], config["num_attention_heads"], pre_norm=False,
        activation=common_spec.Activation.GELU, layernorm_embedding=True, num_source_embeddings=2,
        embeddings_merge=common_spec.EmbeddingsMerge.ADD)
    spec = transformer_spec.TransformerEncoderModelSpec(codificador, pooling_layer=True,
                                                        pooling_activation=common_spec.Activation.Tanh)
    codificador.scale_embeddings = False
    codificador.embeddings[0].weight = w("bert.embeddings.word_embeddings.weight")
    codificador.embeddings[1].weight = w("bert.embeddings.token_type_embeddings.weight")
    codificador.position_encodings.encodings = w("bert.embeddings.position_embeddings.weight")
    norma(codificador.layernorm_embedding, "bert.embeddings.LayerNorm")
    lineal(spec.pooler_dense, "bert.pooler.dense")
    for i, capa in enumerate(codificador.layer):
        b = f"bert.encoder.layer.{i}"
        qkv = [f"{b}.attention.self.{x}" for x in ("query", "key", "value")]
        capa.self_attention.linear[0].weight = np.concatenate([w(f"{n}.weight") for n in qkv])
        capa.self_attention.linear[0].bias = np.concatenate([w(f"{n}.bias") for n in qkv])
        lineal(capa.self_attention.linear[1], f"{b}.attention.output.dense")
        norma(capa.self_attention.layer_norm, f"{b}.attention.output.LayerNorm")
        lineal(capa.ffn.linear_0, f"{b}.intermediate.dense")
        lineal(capa.ffn.linear_1, f"{b}.output.dense")
        norma(capa.ffn.layer_norm, f"{b}.output.LayerNorm")
    spec.register_vocabulary(vocabulario)
    spec.config.unk_token = ESPECIALES["unk"]
    spec.config.layer_norm_epsilon = config["layer_norm_eps"]

    class DesdeNumpy(Converter):
        def _load(self):
            return spec

    destino = Path(destino)
    DesdeNumpy().convert(str(destino), quantization=cuantizacion, force=True)
    (destino / "vocab.txt").write_text("\n".join(vocabulario), encoding="utf-8")
    np.savez(destino / "cabeza.npz", peso=w("classifier.weight"), sesgo=w("classifier.bias"))
    (destino / "beto.json").write_text(json.dumps({"clases": list(clases), "max_tokens": max_tokens,
                                                   "cuantizacion": cuantizacion, **(extra or {})},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    return destino


class ClasificadorBETO:
    """Clasificador con la interfaz de scikit-learn sobre la columna `texto_norm`.

    Los pesos se cargan con la primera predicción y no se guardan al serializar: el .joblib solo lleva la ruta."""

    def __init__(self, ruta, temperatura: float = 1.0, hilos: int = 0):
        self.ruta, self.temperatura, self.hilos = str(ruta), float(temperatura), int(hilos)
        datos = json.loads((Path(ruta) / "beto.json").read_text(encoding="utf-8"))
        self.classes_ = np.asarray(datos["clases"], dtype=object)
        self.max_tokens = datos["max_tokens"]
        self._modelo = None

    def __getstate__(self):
        return {**self.__dict__, "_modelo": None}

    def cargar(self):
        if self._modelo is None:
            import ctranslate2

            ruta = Path(self.ruta)
            vocabulario = (ruta / "vocab.txt").read_bytes().decode("utf-8").split("\n")     # sin convertir "\r"
            with np.load(ruta / "cabeza.npz") as cabeza:
                peso, sesgo = cabeza["peso"], cabeza["sesgo"]
            codificador = ctranslate2.Encoder(str(ruta), device="cpu", compute_type="default", intra_threads=self.hilos)
            self._modelo = WordPiece(vocabulario, self.max_tokens), codificador, peso, sesgo
        return self._modelo

    def logits(self, textos, lote: int = 16) -> np.ndarray:
        tokenizador, codificador, peso, sesgo = self.cargar()
        ids = [tokenizador.codificar(t) for t in textos]
        orden = sorted(range(len(ids)), key=lambda i: len(ids[i]))         # lotes de longitud parecida
        salida = np.zeros((len(ids), len(self.classes_)), dtype=np.float32)
        for i in range(0, len(orden), lote):
            grupo = orden[i:i + lote]
            entradas = [ids[j] for j in grupo]
            r = codificador.forward_batch(entradas, token_type_ids=[[0] * len(e) for e in entradas])
            salida[grupo] = np.asarray(r.pooler_output) @ peso.T + sesgo
        return salida

    def predict_proba(self, D) -> np.ndarray:
        return softmax(self.logits(list(D.texto_norm)) / self.temperatura)

    def predict(self, D) -> np.ndarray:
        return self.classes_[self.logits(list(D.texto_norm)).argmax(axis=1)]

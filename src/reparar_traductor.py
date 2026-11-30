"""Repara el vocabulario del traductor wayuunaiki convertido a CTranslate2.

El conversor de CTranslate2 arma el vocabulario con `tokenizer.get_vocab()`, que es un diccionario. El tokenizador
de Uniandes trae una pieza que se llama literalmente "<pad>" (id 256001); esa pieza pisa al <pad> real (id 1) y
todo el vocabulario queda corrido una posición, con un "madeupword0" de relleno al final. Con ese vocabulario el
modelo traduce basura ("diffiċli diffiċli ...") sin dar ningún error.

Este script reinserta <pad> en la posición 1, quita el relleno y verifica TODAS las posiciones contra el
tokenizador (sentencepiece.bpe.model). Guarda el original como shared_vocabulary.desalineado.json.

Uso (cada vez que se descomprima de nuevo el .zip de Colab en models/traductor_wayuu/):
    python -m src.reparar_traductor
"""
import json
import sys
from pathlib import Path

from app.traductor_wayuu import RUTA


def alineado(vocab: list[str], piezas: list[str]) -> bool:
    """El orden correcto es el de NllbTokenizer: <s> <pad> </s> <unk>, luego la pieza i-1 en la posición i."""
    return (vocab[:4] == ["<s>", "<pad>", "</s>", "<unk>"]
            and all(vocab[i] == piezas[i - 1] for i in range(4, len(piezas) + 1))
            and vocab[len(piezas) + 203] == "way_Latn" and vocab[len(piezas) + 204] == "<mask>")


def reparar(ruta: Path = RUTA) -> str:
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(ruta / "sentencepiece.bpe.model"))
    piezas = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    archivo = ruta / "shared_vocabulary.json"
    vocab = json.load(open(archivo, encoding="utf-8"))
    if alineado(vocab, piezas):
        return "El vocabulario ya estaba alineado: no se cambió nada."
    corrido = vocab[:1] + ["<pad>"] + vocab[1:-1]
    if not (vocab[-1].startswith("madeupword") and alineado(corrido, piezas)):
        raise SystemExit("El vocabulario está desalineado de una forma distinta a la conocida: no se tocó.")
    archivo.replace(ruta / "shared_vocabulary.desalineado.json")
    json.dump(corrido, open(archivo, "w", encoding="utf-8"), ensure_ascii=False)
    return f"Vocabulario reparado y verificado ({len(corrido)} posiciones). El original quedó en shared_vocabulary.desalineado.json."


if __name__ == "__main__":
    print(reparar(Path(sys.argv[1]) if len(sys.argv) > 1 else RUTA))

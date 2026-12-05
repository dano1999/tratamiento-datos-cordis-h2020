"""Lematización de los resúmenes con spaCy para TF-IDF y Word2Vec.

Se quedan los lemas alfabéticos en minúsculas, sin stopwords ni palabras de menos de
tres letras. No aprende nada del corpus, así que se aplica a todo el dataset sin fuga.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

import spacy

SPACY_MODEL = "en_core_web_sm"
MIN_TOKEN_LEN = 3


def load_nlp() -> spacy.language.Language:
    """Carga spaCy sin el parser ni el reconocedor de entidades.

    Solo hacen falta tokenizar y lematizar, y así va más rápido.
    """
    return spacy.load(SPACY_MODEL, disable=["parser", "ner"])


def clean_doc(doc: spacy.tokens.Doc) -> list[str]:
    """Lemas útiles de un documento ya procesado por spaCy."""
    return [
        tok.lemma_.lower()
        for tok in doc
        if tok.is_alpha and not tok.is_stop and len(tok) >= MIN_TOKEN_LEN
    ]


def tokenize_corpus(
    texts: Iterable[str], n_process: int = 1, batch_size: int = 256
) -> Iterator[list[str]]:
    """Lematiza una colección de textos manteniendo el orden.

    Con n_process > 1 spaCy usa varios procesos, y en Windows el script debe ir protegido
    con `if __name__ == "__main__":`.
    """
    nlp = load_nlp()
    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        yield clean_doc(doc)

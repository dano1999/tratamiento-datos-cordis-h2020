"""Preprocesamiento lingüístico de los resúmenes para TF-IDF y Word2Vec.

Cada resumen se convierte en una lista de lemas en minúsculas, quitando
puntuación, números, palabras vacías y tokens de uno o dos caracteres. Es una
transformación documento a documento que no aprende nada del corpus, así que
puede aplicarse a todos los proyectos antes de separar las particiones sin
filtrar información de validación o test. Lo que sí aprende de los datos
(vocabulario, IDF, embeddings) se ajusta después solo con entrenamiento.

Los embeddings contextuales no usan este preprocesamiento: trabajan con el
texto original.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

import spacy

SPACY_MODEL = "en_core_web_sm"
MIN_TOKEN_LEN = 3


def load_nlp() -> spacy.language.Language:
    """Carga spaCy sin el analizador sintáctico ni el de entidades.

    Solo hacen falta la tokenización y la lematización; desactivar el resto
    multiplica la velocidad sin cambiar los lemas.
    """
    return spacy.load(SPACY_MODEL, disable=["parser", "ner"])


def clean_doc(doc: spacy.tokens.Doc) -> list[str]:
    """Devuelve los lemas útiles de un documento ya procesado por spaCy."""
    return [
        tok.lemma_.lower()
        for tok in doc
        if tok.is_alpha and not tok.is_stop and len(tok) >= MIN_TOKEN_LEN
    ]


def tokenize_corpus(
    texts: Iterable[str], n_process: int = 1, batch_size: int = 256
) -> Iterator[list[str]]:
    """Aplica el pipeline a una colección de textos, manteniendo el orden.

    Con n_process > 1 spaCy reparte el trabajo entre procesos; en Windows el
    script que lo llame debe estar protegido con `if __name__ == "__main__":`.
    """
    nlp = load_nlp()
    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        yield clean_doc(doc)

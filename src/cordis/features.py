"""Representaciones vectoriales de los resúmenes: TF-IDF y Word2Vec.

Todo lo que se aprende de los datos (vocabulario, IDF, embeddings) se ajusta
solo con entrenamiento y se aplica sin cambios a validación y test, para no
filtrar información de las particiones de evaluación.
"""
from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from cordis import config


def join_tokens(tokens: Sequence[Sequence[str]]) -> list[str]:
    """Une las listas de lemas en cadenas separadas por espacios.

    Así los vectorizadores de scikit-learn trabajan sobre el texto ya
    preprocesado sin volver a tokenizarlo.
    """
    return [" ".join(t) for t in tokens]


def make_tfidf(min_df: int = 5, max_df: float = 0.5, ngram_range: tuple[int, int] = (1, 1),
               sublinear_tf: bool = True, max_features: int | None = None) -> TfidfVectorizer:
    """Crea un vectorizador TF-IDF para texto ya lematizado.

    `max_df` elimina los términos presentes en una fracción muy alta de
    documentos, que en este corpus son expresiones propias del género
    («project», «research», «new») y no ayudan a distinguir disciplinas.
    `sublinear_tf` usa 1 + log(tf) para que un término repetido muchas veces no
    domine el vector del documento.
    """
    return TfidfVectorizer(
        lowercase=False, token_pattern=r"\S+", min_df=min_df, max_df=max_df,
        ngram_range=ngram_range, sublinear_tf=sublinear_tf, max_features=max_features,
        dtype=np.float32,
    )


def _stable_hash(text: str) -> int:
    """Hash determinista para inicializar los vectores de Word2Vec.

    gensim usa por defecto el `hash` de Python, que cambia entre ejecuciones.
    Con este hash, la misma semilla da siempre los mismos embeddings.
    """
    return zlib.crc32(text.encode("utf-8"))


def train_word2vec(train_tokens: Sequence[Sequence[str]], vector_size: int = 200,
                   window: int = 5, min_count: int = 5, sg: int = 1, epochs: int = 10,
                   workers: int = 1, seed: int = config.SEED) -> Word2Vec:
    """Entrena Word2Vec (skip-gram por defecto) solo con los resúmenes de entrenamiento.

    Con `workers=1` el resultado es exactamente reproducible, y con más hilos es
    más rápido, pero el orden de las actualizaciones varía entre ejecuciones.
    """
    return Word2Vec(
        sentences=[list(t) for t in train_tokens], vector_size=vector_size, window=window,
        min_count=min_count, sg=sg, epochs=epochs, workers=workers, seed=seed,
        hashfxn=_stable_hash,
    )


def doc_vectors(tokens: Sequence[Sequence[str]], w2v: Word2Vec,
                weighting: str = "mean", tfidf: TfidfVectorizer | None = None) -> np.ndarray:
    """Representa cada documento como la media de los vectores de sus palabras.

    Con weighting="mean" es la media simple, y con weighting="tfidf", la media
    ponderada por el peso TF-IDF de cada palabra, que necesita un vectorizador de
    unigramas ajustado con entrenamiento. Las palabras sin embedding se omiten y
    un documento sin ninguna queda como vector de ceros.
    """
    vocab = w2v.wv.index_to_key
    emb = w2v.wv.vectors.astype(np.float32)
    texts = join_tokens(tokens)
    if weighting == "mean":
        counts = CountVectorizer(lowercase=False, token_pattern=r"\S+", vocabulary=vocab,
                                 dtype=np.float32).transform(texts)
    elif weighting == "tfidf":
        if tfidf is None:
            raise ValueError("weighting='tfidf' necesita un TfidfVectorizer ajustado")
        # Pesos TF-IDF restringidos a las palabras que también tienen embedding
        tf_vocab = tfidf.vocabulary_
        cols = np.array([tf_vocab.get(w, -1) for w in vocab])
        keep = cols >= 0
        counts = tfidf.transform(texts)[:, cols[keep]]
        emb = emb[keep]
    else:
        raise ValueError(f"weighting desconocido: {weighting}")
    totals = np.asarray(counts.sum(axis=1)).ravel()
    vecs = np.asarray(counts @ emb)
    nonzero = totals > 0
    vecs[nonzero] /= totals[nonzero, None]
    return vecs


def oov_stats(tokens: Sequence[Sequence[str]], w2v: Word2Vec) -> dict:
    """Mide qué fracción de tokens no tiene embedding y cuántos documentos quedan vacíos."""
    vocab = w2v.wv.key_to_index
    n_tok = n_oov = n_empty = 0
    for doc in tokens:
        inside = sum(1 for t in doc if t in vocab)
        n_tok += len(doc)
        n_oov += len(doc) - inside
        n_empty += inside == 0
    return {"pct_oov_tokens": round(100 * n_oov / max(n_tok, 1), 2),
            "docs_without_known_tokens": int(n_empty)}

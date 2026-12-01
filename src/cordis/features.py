"""Representaciones vectoriales de los resúmenes: TF-IDF y Word2Vec.

Todo lo que se estima a partir de los datos (vocabulario, IDF, embeddings,
escalado) se ajusta únicamente con los documentos de entrenamiento y después
se aplica sin cambios a validación y test. Ajustarlo con todo el corpus
filtraría información de las particiones de evaluación e inflaría los
resultados.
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

    Así los vectorizadores de scikit-learn pueden trabajar sobre el texto ya
    preprocesado sin volver a tokenizarlo, y siguen admitiendo n-gramas.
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

    gensim usa por defecto el `hash` de Python, que cambia entre ejecuciones;
    con este hash, la misma semilla da siempre los mismos embeddings.
    """
    return zlib.crc32(text.encode("utf-8"))


def train_word2vec(train_tokens: Sequence[Sequence[str]], vector_size: int = 200,
                   window: int = 5, min_count: int = 5, sg: int = 1, epochs: int = 10,
                   workers: int = 1, seed: int = config.SEED) -> Word2Vec:
    """Entrena Word2Vec (skip-gram por defecto) solo con los resúmenes de entrenamiento.

    Con `workers=1` el resultado es exactamente reproducible; con más hilos es
    más rápido, pero el orden de las actualizaciones varía entre ejecuciones.
    """
    return Word2Vec(
        sentences=[list(t) for t in train_tokens], vector_size=vector_size, window=window,
        min_count=min_count, sg=sg, epochs=epochs, workers=workers, seed=seed,
        hashfxn=_stable_hash,
    )


def doc_vectors(tokens: Sequence[Sequence[str]], w2v: Word2Vec,
                weighting: str = "mean", tfidf: TfidfVectorizer | None = None) -> np.ndarray:
    """Convierte cada documento en la media de los vectores de sus palabras.

    weighting="mean": media simple de los vectores de los tokens que están en
        el vocabulario de Word2Vec (las palabras fuera de vocabulario se omiten).
    weighting="tfidf": media ponderada por el peso TF-IDF de cada palabra en el
        documento, para que los términos característicos pesen más que los
        comunes. Requiere un vectorizador TF-IDF de unigramas ya ajustado con
        entrenamiento.
    Un documento sin ningún token en el vocabulario queda como vector de ceros.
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

"""Construye las representaciones TF-IDF y Word2Vec y mide sus propiedades.

TF-IDF se calcula aquí con la configuración de partida solo para describirlo
(tamaño del vocabulario, dispersión); sus hiperparámetros definitivos se
eligen en validación junto con cada modelo. Word2Vec, que es lo costoso, se
entrena una sola vez con los resúmenes de entrenamiento y se guarda.

Entrada : data/processed/dataset.parquet, data/processed/tokens.parquet
Salida  : data/processed/w2v.model, data/processed/w2v_mean.npy, data/processed/w2v_tfidf.npy
          results/representations_summary.json

Uso:  python scripts/04_representations.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from cordis import config
from cordis.data import load_dataset
from cordis.features import doc_vectors, join_tokens, make_tfidf, oov_stats, train_word2vec

TOKENS_PARQUET = config.PROCESSED_DIR / "tokens.parquet"
W2V_MODEL = config.PROCESSED_DIR / "w2v.model"

# Palabras para comprobar a simple vista que los embeddings tienen sentido
PROBE_WORDS = ["solar", "cancer", "quantum", "migration", "manuscript", "crop"]


def main() -> None:
    config.ensure_dirs()
    ds = load_dataset()
    tok = pd.read_parquet(TOKENS_PARQUET)
    if not (tok["projectID"].to_numpy() == ds["projectID"].to_numpy()).all():
        raise RuntimeError("tokens.parquet no corresponde al dataset: ejecuta 03_preprocess.py")
    tokens = tok["tokens"].map(list).tolist()
    is_train = (ds["split"] == "train").to_numpy()
    train_tokens = [t for t, m in zip(tokens, is_train) if m]
    out: dict = {}

    # --- TF-IDF con la configuración de partida (solo descriptivo) ---
    tfidf = make_tfidf()
    x_train = tfidf.fit_transform(join_tokens(train_tokens))
    out["tfidf_default"] = {
        "params": {"min_df": 5, "max_df": 0.5, "ngram_range": [1, 1], "sublinear_tf": True},
        "vocab_size": int(x_train.shape[1]),
        "pct_nonzero": round(float(100 * x_train.nnz / np.prod(x_train.shape)), 3),
        "mean_terms_per_doc": round(float(x_train.nnz / x_train.shape[0]), 1),
    }
    # Términos que elimina max_df: las «palabras vacías del dominio», ordenadas
    # de más a menos frecuente (menor IDF = aparecen en más documentos)
    no_max_df = make_tfidf(max_df=1.0).fit(join_tokens(train_tokens))
    removed = set(no_max_df.vocabulary_) - set(tfidf.vocabulary_)
    removed = sorted(removed, key=lambda t: no_max_df.idf_[no_max_df.vocabulary_[t]])
    out["tfidf_default"]["terms_removed_by_max_df"] = removed
    bigram = make_tfidf(ngram_range=(1, 2)).fit(join_tokens(train_tokens))
    out["tfidf_bigrams_vocab_size"] = len(bigram.vocabulary_)
    print("TF-IDF:", out["tfidf_default"], "| con bigramas:", out["tfidf_bigrams_vocab_size"])

    # --- Word2Vec entrenado solo con train ---
    print("Entrenando Word2Vec con los resúmenes de entrenamiento...")
    t0 = time.time()
    w2v = train_word2vec(train_tokens)
    out["w2v"] = {
        "params": {"vector_size": 200, "window": 5, "min_count": 5, "sg": 1, "epochs": 10},
        "vocab_size": len(w2v.wv),
        "train_seconds": round(time.time() - t0, 1),
    }
    w2v.save(str(W2V_MODEL))
    for split in ("train", "val", "test"):
        sub = [t for t, s in zip(tokens, ds["split"]) if s == split]
        out["w2v"][f"oov_{split}"] = oov_stats(sub, w2v)
    out["w2v"]["neighbours"] = {
        w: [n for n, _ in w2v.wv.most_similar(w, topn=6)] for w in PROBE_WORDS if w in w2v.wv
    }
    print("Word2Vec:", json.dumps(out["w2v"], indent=2, ensure_ascii=False))

    # --- Vectores de documento (media simple y media ponderada por TF-IDF) ---
    np.save(config.PROCESSED_DIR / "w2v_mean.npy", doc_vectors(tokens, w2v, "mean"))
    np.save(config.PROCESSED_DIR / "w2v_tfidf.npy", doc_vectors(tokens, w2v, "tfidf", tfidf))

    with open(config.RESULTS_DIR / "representations_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nGuardado en data/processed/ y results/representations_summary.json")


if __name__ == "__main__":
    main()

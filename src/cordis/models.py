"""Representaciones de entrada, clasificadores de scikit-learn y métricas comunes.

Todos los experimentos comparten la misma partición y las mismas métricas, de
forma que cualquier diferencia entre configuraciones se debe a la
representación o al modelo y no a cómo se han medido.

La métrica de selección es la macro-F1: con 39 clases muy desbalanceadas, la
accuracy premia a un modelo que acierte las clases grandes aunque ignore las
pequeñas, mientras que la macro-F1 pondera por igual el rendimiento en cada
clase.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from cordis import config
from cordis.features import join_tokens, make_tfidf

TOKENS_PARQUET = config.PROCESSED_DIR / "tokens.parquet"

# Representaciones densas ya calculadas (una fila por proyecto, en el orden del dataset)
DENSE_FILES = {
    "w2v_mean": "w2v_mean.npy",
    "w2v_tfidf": "w2v_tfidf.npy",
    "roberta": "emb_roberta-base.npy",
}


def scores(y_true, y_pred) -> dict:
    """Métricas de clasificación multiclase usadas en todo el proyecto."""
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def load_texts() -> np.ndarray:
    """Resúmenes lematizados como cadenas, en el orden del dataset."""
    tok = pd.read_parquet(TOKENS_PARQUET)
    return np.array(join_tokens(tok["tokens"].map(list)), dtype=object)


def tfidf_split(texts: np.ndarray, masks: dict[str, np.ndarray], **params) -> dict[str, sparse.csr_matrix]:
    """TF-IDF ajustado con train y aplicado al resto de particiones."""
    vec = make_tfidf(**params)
    out = {"train": vec.fit_transform(texts[masks["train"]])}
    for name, mask in masks.items():
        if name != "train":
            out[name] = vec.transform(texts[mask])
    return out


def dense_split(name: str, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Representación densa estandarizada con la media y la desviación de train.

    Sin estandarizar, las dimensiones con mayor escala dominarían la
    regularización de los modelos lineales.
    """
    x = np.load(config.PROCESSED_DIR / DENSE_FILES[name]).astype(np.float32)
    scaler = StandardScaler().fit(x[masks["train"]])
    return {split: scaler.transform(x[mask]).astype(np.float32) for split, mask in masks.items()}


def build_estimator(model: str, params: dict, dense: bool):
    """Crea un clasificador de scikit-learn a partir de su nombre y sus hiperparámetros.

    - "logreg": regresión logística multinomial; además de la clase, da
      probabilidades interpretables.
    - "linsvc": SVM lineal; con representaciones dispersas de alta dimensión
      suele ser tan buena o mejor que la logística y mucho más rápida.
    Con vectores densos de pocas dimensiones y muchas muestras se resuelve el
    problema primal (`dual=False`), que es mucho más rápido.
    """
    if model == "logreg":
        return LogisticRegression(max_iter=3000, random_state=config.SEED, **params)
    if model == "linsvc":
        return LinearSVC(dual=not dense, max_iter=5000, random_state=config.SEED, **params)
    raise ValueError(f"modelo desconocido: {model}")


# Rejillas de búsqueda: C controla la regularización (C pequeño = más regularización).
# Es la segunda ronda: en la primera, el óptimo de la SVM sobre TF-IDF quedó en el
# valor más alto probado (C=1) y el de los modelos sobre RoBERTa en los más bajos,
# así que se desplazó la rejilla hacia esos extremos y se quitaron los valores que
# siempre eran peores y además los más lentos (SVM densa con C=1, logística con C=30).
SKLEARN_GRID = {
    "tfidf_vectorizer": [
        {"max_df": max_df, "ngram_range": ngram}
        for max_df in (0.1, 0.25, 0.5) for ngram in ((1, 1), (1, 2))
    ],
    "sparse": {
        "linsvc": [{"C": c, "class_weight": w} for c in (0.1, 0.3, 1.0, 3.0) for w in (None, "balanced")],
        "logreg": [{"C": c, "class_weight": w} for c in (1.0, 3.0, 10.0) for w in (None, "balanced")],
    },
    "dense": {
        "linsvc": [{"C": c, "class_weight": w} for c in (0.0001, 0.001, 0.01, 0.1) for w in (None, "balanced")],
        "logreg": [{"C": c, "class_weight": w} for c in (0.001, 0.01, 0.1, 1.0) for w in (None, "balanced")],
    },
}

"""Clasificación multietiqueta de nivel 2: predecir todas las disciplinas de cada proyecto.

El proyecto básico reduce cada proyecto a una sola disciplina, aunque dos de
cada tres tienen varias. Aquí se usan todas como objetivo y se entrena un
clasificador binario independiente por disciplina (one-vs-rest). Cada uno da
una puntuación, y el conjunto predicho son las disciplinas que superan un
umbral común, elegido en validación. Si ninguna lo supera, se predice la de
mayor puntuación, porque todo proyecto tiene al menos una disciplina.

Las métricas se calculan a partir de los aciertos, falsos positivos y falsos
negativos de cada disciplina, de modo que el bootstrap del test es rápido y
los modelos de etiqueta única se pueden evaluar igual, como si predijeran un
conjunto de una sola disciplina.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.multiclass import OneVsRestClassifier

from cordis.models import build_estimator

# Umbrales que se prueban en validación. Las probabilidades (regresión
# logística, softmax del fine-tuning) van de 0 a 1; las puntuaciones de la SVM
# son distancias al hiperplano, con 0 como frontera por defecto.
THRESHOLD_GRID = {
    "proba": np.round(np.arange(0.01, 0.951, 0.01), 2),
    "margin": np.round(np.arange(-1.0, 1.001, 0.02), 2),
}
SCORE_KIND = {"logreg": "proba", "linsvc": "margin"}


def label_matrix(label_lists: Iterable[Iterable[int]], classes: np.ndarray) -> np.ndarray:
    """Matriz binaria proyectos × disciplinas con un 1 en cada disciplina del proyecto.

    Las disciplinas que no están en `classes` se ignoran.
    """
    idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(label_lists), len(classes)), dtype=np.uint8)
    for row, lst in enumerate(label_lists):
        for c in lst:
            if c in idx:
                y[row, idx[c]] = 1
    return y


def single_to_matrix(y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Convierte predicciones de etiqueta única en conjuntos de una sola disciplina."""
    out = np.zeros((len(y_pred), n_classes), dtype=np.uint8)
    out[np.arange(len(y_pred)), y_pred] = 1
    return out


def fit_scores(model: str, params: dict, x: dict, y_train: np.ndarray) -> dict[str, np.ndarray]:
    """Entrena un clasificador binario por disciplina y puntúa validación y test.

    La regresión logística devuelve la probabilidad de cada disciplina y la
    SVM su distancia al hiperplano. En los dos casos, cuanto mayor es la
    puntuación, más seguro está el modelo de que la disciplina corresponde.
    """
    clf = OneVsRestClassifier(build_estimator(model, params, dense=False)).fit(x["train"], y_train)
    score = clf.predict_proba if model == "logreg" else clf.decision_function
    return {s: np.asarray(score(x[s]), dtype=np.float32) for s in ("val", "test")}


def predict_sets(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Disciplinas cuya puntuación supera el umbral, con al menos una por proyecto."""
    pred = (scores >= threshold).astype(np.uint8)
    empty = pred.sum(axis=1) == 0
    pred[empty, scores[empty].argmax(axis=1)] = 1
    return pred


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aciertos, falsos positivos y falsos negativos de cada disciplina."""
    tp = (y_true & y_pred).sum(axis=0).astype(np.int64)
    fp = ((1 - y_true) & y_pred).sum(axis=0).astype(np.int64)
    fn = (y_true & (1 - y_pred)).sum(axis=0).astype(np.int64)
    return tp, fp, fn


def _f1(tp, fp, fn) -> np.ndarray:
    """F1 a partir de los recuentos; vale 0 cuando no hay ni aciertos ni errores."""
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros(np.shape(tp), dtype=float), where=den > 0)


def ml_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Métricas multietiqueta.

    - macro_f1: media de la F1 de cada disciplina (todas pesan igual).
    - micro_f1: F1 sobre todas las decisiones proyecto-disciplina juntas, que
      dominan las disciplinas frecuentes.
    - samples_f1: F1 de cada proyecto entre su conjunto real y el predicho,
      promediada sobre los proyectos.
    - subset_accuracy: proporción de proyectos con el conjunto exacto.
    - mean_labels: número medio de disciplinas predichas por proyecto.
    """
    tp, fp, fn = _counts(y_true, y_pred)
    inter = (y_true & y_pred).sum(axis=1)
    sizes = y_true.sum(axis=1) + y_pred.sum(axis=1)
    return {
        "macro_f1": float(_f1(tp, fp, fn).mean()),
        "micro_f1": float(_f1(tp.sum(), fp.sum(), fn.sum())),
        "samples_f1": float(np.mean(np.divide(2 * inter, sizes, out=np.zeros(len(inter)), where=sizes > 0))),
        "subset_accuracy": float((y_true == y_pred).all(axis=1).mean()),
        "mean_labels": float(y_pred.sum(axis=1).mean()),
    }


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """F1 de cada disciplina."""
    return _f1(*_counts(y_true, y_pred))


def choose_threshold(scores: np.ndarray, y_true: np.ndarray, grid: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Umbral con mejor macro-F1 en validación y la curva completa de métricas."""
    rows = [{"threshold": float(t), **ml_scores(y_true, predict_sets(scores, t))} for t in grid]
    curve = pd.DataFrame(rows)
    best = float(curve.loc[curve["macro_f1"].idxmax(), "threshold"])
    return best, curve


def bootstrap_ml(y_true: np.ndarray, preds: dict[str, np.ndarray], pairs: list[tuple[str, str]],
                 n_boot: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intervalos de confianza por sistema y diferencias pareadas entre pares de sistemas.

    Igual que en la evaluación de etiqueta única, todos los sistemas se miden
    sobre las mismas muestras bootstrap, así que las diferencias son pareadas.
    Cada par (a, b) da la diferencia a − b en las cuatro métricas, con su IC
    95 %; es significativa si el intervalo no contiene el cero.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    names = list(preds)
    metrics = ("macro_f1", "micro_f1", "samples_f1", "subset_accuracy")
    boot = {m: np.zeros((n_boot, len(names))) for m in metrics}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        for j, name in enumerate(names):
            s = ml_scores(yt, preds[name][idx])
            for m in metrics:
                boot[m][b, j] = s[m]

    rows = []
    for j, name in enumerate(names):
        row = {"system": name, **ml_scores(y_true, preds[name])}
        for m in metrics:
            row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(boot[m][:, j], [2.5, 97.5])
        rows.append(row)
    ci = pd.DataFrame(rows)

    diffs = []
    for a, b in pairs:
        ia, ib = names.index(a), names.index(b)
        row = {"a": a, "b": b}
        for m in metrics:
            d = boot[m][:, ia] - boot[m][:, ib]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row.update({f"diff_{m}": ci.loc[ia, m] - ci.loc[ib, m], f"diff_{m}_lo": lo,
                        f"diff_{m}_hi": hi, f"significant_{m}": bool(lo > 0 or hi < 0)})
        diffs.append(row)
    return ci, pd.DataFrame(diffs)

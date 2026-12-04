"""Evaluación en test: incertidumbre, significancia y análisis de errores.

El test tiene 4.800 documentos, así que cualquier métrica calculada sobre él
tiene un error de muestreo. Para no interpretar diferencias que podrían
deberse al azar se usa bootstrap: se remuestrean los documentos de test con
reemplazo muchas veces y se recalcula la métrica en cada remuestreo.

- El intervalo de confianza al 95 % de un sistema son los percentiles 2,5 y
  97,5 de su métrica en los remuestreos.
- Para comparar dos sistemas se usa bootstrap pareado: en cada remuestreo se
  evalúan los dos sobre los mismos documentos y se guarda la diferencia. Si el
  intervalo de esa diferencia no contiene el cero, la diferencia es
  significativa al 95 %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def macro_f1_fast(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 con etiquetas codificadas 0..n_classes-1 (equivalente a scikit-learn).

    Como `f1_score(average="macro")`, promedia sobre las clases que aparecen en
    las etiquetas reales o en las predicciones. Está escrita con `bincount`
    porque en el bootstrap se calcula decenas de miles de veces.
    """
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    present = (support + predicted) > 0
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[present].mean())


def bootstrap(y_true: np.ndarray, preds: dict[str, np.ndarray], n_classes: int,
              reference: str, n_boot: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intervalos de confianza por sistema y diferencias pareadas frente a `reference`.

    Devuelve dos tablas: la primera con macro-F1 y accuracy (valor e IC 95 %)
    de cada sistema; la segunda con la diferencia de macro-F1 de cada sistema
    respecto al de referencia, su IC 95 % y si es significativa.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    names = list(preds)
    f1s = np.zeros((n_boot, len(names)))
    accs = np.zeros((n_boot, len(names)))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        for j, name in enumerate(names):
            yp = preds[name][idx]
            f1s[b, j] = macro_f1_fast(yt, yp, n_classes)
            accs[b, j] = (yt == yp).mean()

    rows = []
    for j, name in enumerate(names):
        rows.append({
            "system": name,
            "macro_f1": macro_f1_fast(y_true, preds[name], n_classes),
            "macro_f1_lo": np.percentile(f1s[:, j], 2.5),
            "macro_f1_hi": np.percentile(f1s[:, j], 97.5),
            "accuracy": float((y_true == preds[name]).mean()),
            "accuracy_lo": np.percentile(accs[:, j], 2.5),
            "accuracy_hi": np.percentile(accs[:, j], 97.5),
        })
    ci = pd.DataFrame(rows)

    ref = names.index(reference)
    diffs = []
    for j, name in enumerate(names):
        if j == ref:
            continue
        d = f1s[:, j] - f1s[:, ref]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs.append({"system": name, "reference": reference,
                      "diff_macro_f1": ci.loc[j, "macro_f1"] - ci.loc[ref, "macro_f1"],
                      "diff_lo": lo, "diff_hi": hi, "significant": bool(lo > 0 or hi < 0)})
    return ci, pd.DataFrame(diffs)


def error_breakdown(y_true: np.ndarray, y_pred: np.ndarray, parent: np.ndarray,
                    all_l2: list[set[int]]) -> dict:
    """Clasifica los errores según la taxonomía y las etiquetas descartadas.

    parent[c]: índice de la categoría de nivel 1 de la clase c.
    all_l2[i]: conjunto de clases de nivel 2 que tenía el documento i (todas,
        no solo la elegida como etiqueta).

    Devuelve el porcentaje de errores entre categorías hermanas (mismo nivel 1),
    la tasa que cabría esperar si los errores se repartieran al azar entre las
    demás clases, y el porcentaje de errores en los que la clase predicha era
    una de las categorías descartadas del proyecto (errores «aparentes»).
    """
    wrong = np.flatnonzero(y_true != y_pred)
    n_classes = len(parent)
    sibling = parent[y_true[wrong]] == parent[y_pred[wrong]]
    # Azar: fracción de las otras 38 clases que son hermanas de la clase real
    n_siblings = np.array([(parent == parent[c]).sum() - 1 for c in range(n_classes)])
    expected = (n_siblings[y_true[wrong]] / (n_classes - 1)).mean()
    in_discarded = np.array([y_pred[i] in all_l2[i] for i in wrong])
    return {
        "n_test": int(len(y_true)),
        "n_errors": int(len(wrong)),
        "pct_errors_sibling": round(100 * sibling.mean(), 1),
        "pct_errors_sibling_if_random": round(100 * expected, 1),
        "pct_errors_in_discarded_labels": round(100 * in_discarded.mean(), 1),
        "pct_errors_sibling_or_discarded": round(100 * (sibling | in_discarded).mean(), 1),
        "accuracy_counting_any_label": round(
            float(np.mean([p == t or p in s for t, p, s in zip(y_true, y_pred, all_l2)])), 4),
    }


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, names: list[str],
                   parent: np.ndarray, k: int = 15) -> pd.DataFrame:
    """Pares (real → predicha) más frecuentes entre los errores."""
    wrong = y_true != y_pred
    pairs = pd.DataFrame({"true": y_true[wrong], "pred": y_pred[wrong]}).value_counts().head(k)
    support = np.bincount(y_true, minlength=len(names))
    return pd.DataFrame([
        {"real": names[t], "predicha": names[p], "n": int(n),
         "pct_de_la_clase_real": round(100 * n / support[t], 1),
         "hermanas": bool(parent[t] == parent[p])}
        for (t, p), n in pairs.items()
    ])

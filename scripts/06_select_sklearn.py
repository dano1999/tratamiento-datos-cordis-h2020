"""Selección de hiperparámetros de los modelos de scikit-learn sobre validación.

Para cada representación (TF-IDF, Word2Vec con media simple, Word2Vec con media
ponderada y embeddings de RoBERTa congelado) y cada modelo (regresión
logística y SVM lineal), se entrena con train cada combinación de la rejilla y
se mide en validación. El test no se usa en ningún momento.

Las combinaciones se reparten entre varios procesos; el resultado no depende
del número de procesos.

Entrada : data/processed/dataset.parquet, tokens.parquet, w2v_*.npy, emb_roberta-base.npy
Salida  : results/sklearn_selection.csv   (todas las combinaciones probadas)
          results/sklearn_best.json       (mejor combinación por representación y modelo)

Uso:  python scripts/06_select_sklearn.py [--n-jobs 12] [--quick]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

from cordis import config
from cordis.data import load_dataset
from cordis.models import SKLEARN_GRID, build_estimator, dense_split, load_texts, scores, tfidf_split


def fit_and_score(rep: str, rep_params: dict, model: str, params: dict,
                  x_train, y_train, x_val, y_val, dense: bool) -> dict:
    """Entrena una combinación con train y devuelve sus métricas en validación."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = build_estimator(model, params, dense).fit(x_train, y_train)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    row = {"representation": rep, "rep_params": json.dumps(rep_params), "model": model,
           "params": json.dumps(params), "converged": converged,
           "fit_seconds": round(time.time() - t0, 1)}
    row.update({f"val_{k}": round(v, 4) for k, v in scores(y_val, clf.predict(x_val)).items()})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=12, help="procesos en paralelo")
    ap.add_argument("--quick", action="store_true",
                    help="rejilla reducida, solo para comprobar que todo funciona")
    args = ap.parse_args()
    config.ensure_dirs()

    ds = load_dataset()
    masks = {s: (ds["split"] == s).to_numpy() for s in ("train", "val")}
    y = ds["label_l2"].astype(int).to_numpy()
    y_train, y_val = y[masks["train"]], y[masks["val"]]

    grid = SKLEARN_GRID
    if args.quick:
        grid = {"tfidf_vectorizer": grid["tfidf_vectorizer"][:1],
                "sparse": {m: g[:2] for m, g in grid["sparse"].items()},
                "dense": {m: g[:2] for m, g in grid["dense"].items()}}

    # Preparación de las representaciones (las variantes de TF-IDF son lo que más tarda)
    tasks = []
    texts = load_texts()
    dense_reps = ("w2v_mean", "w2v_tfidf", "roberta")
    steps = [("tfidf", v) for v in grid["tfidf_vectorizer"]] + [(r, None) for r in dense_reps]
    for rep, vec_params in tqdm(steps, desc="Preparando representaciones", unit="rep"):
        if rep == "tfidf":
            x = tfidf_split(texts, masks, **vec_params)
            tasks += [("tfidf", vec_params, model, p, x["train"], y_train, x["val"], y_val, False)
                      for model, combos in grid["sparse"].items() for p in combos]
        else:
            x = dense_split(rep, masks)
            tasks += [(rep, {}, model, p, x["train"], y_train, x["val"], y_val, True)
                      for model, combos in grid["dense"].items() for p in combos]

    print(f"{len(tasks)} combinaciones en {args.n_jobs} procesos...")
    t0 = time.time()
    rows = Parallel(n_jobs=args.n_jobs, verbose=10)(delayed(fit_and_score)(*t) for t in tasks)
    print(f"Hecho en {(time.time() - t0) / 60:.1f} min")

    res = pd.DataFrame(rows).sort_values(["representation", "model", "val_macro_f1"],
                                         ascending=[True, True, False])
    res.to_csv(config.RESULTS_DIR / "sklearn_selection.csv", index=False)

    best = res.groupby(["representation", "model"], sort=False).head(1)
    best_json = [
        {"representation": r.representation, "rep_params": json.loads(r.rep_params),
         "model": r.model, "params": json.loads(r.params), "val_macro_f1": r.val_macro_f1,
         "val_accuracy": r.val_accuracy, "val_weighted_f1": r.val_weighted_f1}
        for r in best.itertuples()
    ]
    with open(config.RESULTS_DIR / "sklearn_best.json", "w", encoding="utf-8") as f:
        json.dump(best_json, f, indent=2, ensure_ascii=False)

    cols = ["representation", "model", "rep_params", "params", "val_macro_f1", "val_accuracy"]
    print("\nMejor combinación por representación y modelo (validación):")
    print(best[cols].sort_values("val_macro_f1", ascending=False).to_string(index=False))
    if not res["converged"].all():
        print(f"\nAviso: {(~res['converged']).sum()} combinaciones no convergieron del todo "
              "(ver columna 'converged' en el CSV).")


if __name__ == "__main__":
    main()

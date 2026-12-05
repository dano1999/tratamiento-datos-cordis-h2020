"""Extensión: clasificación multietiqueta de nivel 2.

Pregunta: ¿cuánto rendimiento esconde la formulación de etiqueta única? Se
comparan cuatro formas de predecir las disciplinas de nivel 2 de cada
proyecto, todas evaluadas contra el conjunto completo de sus disciplinas:

1. Etiqueta única, una disciplina: los modelos del proyecto básico tal cual.
2. Etiqueta única con umbral: los mismos modelos, pero prediciendo todas las
   disciplinas cuya puntuación supera un umbral elegido en validación.
3. Multietiqueta: un clasificador binario por disciplina (one-vs-rest)
   entrenado con todas las disciplinas del proyecto, con umbral elegido en
   validación.

Comparar 1 con 2 mide lo que se gana solo por predecir varias disciplinas;
comparar 2 con 3, lo que se gana además por entrenar con todas ellas.

Se usa TF-IDF con la configuración ganadora del proyecto básico. La selección
de hiperparámetros y de umbrales se hace en validación, y el test se usa una
sola vez, con intervalos bootstrap y diferencias pareadas.

Entrada : data/processed/dataset.parquet, data/processed/tokens.parquet,
          results/sklearn_best.json,
          data/processed/finetune_probs_{val,test}.npy (opcional)
Salida  : results/multilabel_selection.csv, results/multilabel_test.csv,
          results/multilabel_significance.csv, results/multilabel_per_class.csv,
          results/multilabel_summary.json
          figures/multilabel_threshold.png, figures/multilabel_per_class.png,
          figures/multilabel_cardinality.png

Uso:  python scripts/10_multilabel.py [--n-jobs 12] [--n-boot 1000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cordis import config, plots
from cordis.data import load_dataset
from cordis.models import build_estimator, load_texts, tfidf_split
from cordis.multilabel import (
    SCORE_KIND, THRESHOLD_GRID, bootstrap_ml, choose_threshold, fit_scores, label_matrix,
    ml_scores, per_class_f1, predict_sets, single_to_matrix,
)

# Rejilla de los clasificadores binarios: la misma familia que en el proyecto básico.
# En una primera prueba el óptimo quedó en el valor más alto de C de cada modelo
# (SVM con C=1 y logística con C=10), así que la rejilla se desplazó hacia arriba
# hasta que el óptimo quedó dentro: la SVM alcanza una meseta entre C=3 y C=10.
GRID = {
    "linsvc": [{"C": c, "class_weight": w} for c in (0.3, 1.0, 3.0, 10.0) for w in (None, "balanced")],
    "logreg": [{"C": c, "class_weight": w} for c in (3.0, 10.0, 30.0) for w in (None, "balanced")],
}
QUICK_GRID = {"linsvc": [{"C": 0.3, "class_weight": None}], "logreg": [{"C": 3.0, "class_weight": None}]}

LABELS = {
    "su_svm_top1": "Etiqueta única, SVM (1 disciplina)",
    "su_svm_thr": "Etiqueta única, SVM con umbral",
    "su_ft_top1": "Etiqueta única, fine-tuning (1 disciplina)",
    "su_ft_thr": "Etiqueta única, fine-tuning con umbral",
    "ml_linsvc": "Multietiqueta, SVM con umbral",
    "ml_logreg": "Multietiqueta, regresión logística con umbral",
}
# Cada sistema conserva su color en todas las figuras.
COLORS = {
    "su_svm_top1": plots.CATEGORICAL[1], "su_svm_thr": plots.CATEGORICAL[3],
    "su_ft_top1": plots.CATEGORICAL[4], "su_ft_thr": plots.CATEGORICAL[2],
    "ml_linsvc": plots.CATEGORICAL[0], "ml_logreg": plots.CATEGORICAL[6],
}


def best_tfidf() -> tuple[dict, dict]:
    """Configuración del vectorizador y del mejor modelo de etiqueta única con TF-IDF."""
    best = json.loads((config.RESULTS_DIR / "sklearn_best.json").read_text(encoding="utf-8"))
    b = max((b for b in best if b["representation"] == "tfidf"), key=lambda b: b["val_macro_f1"])
    rep = {**b["rep_params"], "ngram_range": tuple(b["rep_params"]["ngram_range"])}
    return rep, b


def fit_config(model: str, params: dict, x: dict, y_train: np.ndarray, y_val: np.ndarray) -> dict:
    """Entrena una configuración multietiqueta y elige su umbral en validación."""
    s = fit_scores(model, params, x, y_train)
    thr, curve = choose_threshold(s["val"], y_val, THRESHOLD_GRID[SCORE_KIND[model]])
    return {"model": model, "params": params, "scores": s, "threshold": thr, "curve": curve,
            "val": ml_scores(y_val, predict_sets(s["val"], thr))}


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def plot_thresholds(curves: dict[str, tuple[pd.DataFrame, float]]) -> None:
    """Macro-F1 y micro-F1 de validación frente al umbral, con el umbral elegido."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 3.4))
    for ax, (key, (curve, thr)) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(curve["threshold"], curve["macro_f1"], color=plots.CATEGORICAL[0], lw=2, label="macro-F1")
        ax.plot(curve["threshold"], curve["micro_f1"], color=plots.CATEGORICAL[1], lw=2, label="micro-F1")
        ax.axvline(thr, color=plots.TEXT_2, ls="--", lw=1)
        ax.text(thr, ax.get_ylim()[1], f" umbral {thr:g}", fontsize=8, color=plots.TEXT_2, va="top")
        ax.set_title(LABELS[key], fontsize=10)
        ax.set_xlabel("Umbral")
        ax.set_ylabel("Validación")
    np.atleast_1d(axes)[-1].legend(loc="lower right", fontsize=8)
    plots.save(fig, "multilabel_threshold.png")


def plot_per_class(pc: pd.DataFrame, a: str, b: str) -> None:
    """F1 por disciplina de dos sistemas, con todas las disciplinas como objetivo."""
    p = pc.sort_values(b)
    fig, ax = plt.subplots(figsize=(8, 10))
    y = np.arange(len(p))
    ax.hlines(y, p[a], p[b], color=plots.GRID, lw=2)
    ax.plot(p[a], y, "o", color=COLORS[a], ms=7, markeredgecolor="white", label=LABELS[a])
    ax.plot(p[b], y, "o", color=COLORS[b], ms=7, markeredgecolor="white", label=LABELS[b])
    ax.set_yticks(y, p["class"], fontsize=8)
    ax.set_xlabel("F1 en test (todas las disciplinas del proyecto como objetivo)")
    ax.set_title("F1 por disciplina: etiqueta única frente a multietiqueta")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    plots.save(fig, "multilabel_per_class.png")


def plot_cardinality(y_true: np.ndarray, preds: dict[str, np.ndarray]) -> None:
    """Número de disciplinas por proyecto: real frente a predicho."""
    series = {"real": y_true, **preds}
    top = max(int(m.sum(axis=1).max()) for m in series.values())
    k = np.arange(1, top + 1)
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (key, m) in enumerate(series.items()):
        counts = np.bincount(m.sum(axis=1), minlength=top + 1)[1:] / len(m)
        color = plots.TEXT_2 if key == "real" else COLORS[key]
        label = "Real" if key == "real" else LABELS[key]
        ax.bar(k + (i - (len(series) - 1) / 2) * width, counts, width * 0.9, color=color, label=label)
    ax.set_xticks(k)
    ax.set_xlabel("Disciplinas por proyecto")
    ax.set_ylabel("Proporción de proyectos (test)")
    ax.set_title("Número de disciplinas reales y predichas")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    plots.save(fig, "multilabel_cardinality.png")


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=12, help="configuraciones en paralelo")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="una configuración por modelo, para pruebas")
    args = ap.parse_args()
    config.ensure_dirs()
    config.set_seed()
    plots.setup()

    ds = load_dataset()
    masks = {s: (ds["split"] == s).to_numpy() for s in ("train", "val", "test")}
    classes = np.sort(ds["label_l2"].astype(int).unique())
    code_to_idx = {c: i for i, c in enumerate(classes)}
    names = [ds.loc[ds["label_l2"] == c, "label_l2_name"].iloc[0] for c in classes]
    y_single = np.array([code_to_idx[c] for c in ds["label_l2"].astype(int)])
    y_multi = label_matrix(ds["all_l2"], classes)
    ys = {s: y_single[m] for s, m in masks.items()}
    ym = {s: y_multi[m] for s, m in masks.items()}
    dropped = int(sum(c not in code_to_idx for lst in ds["all_l2"] for c in lst))
    print(f"Disciplinas por proyecto: media {y_multi.sum(1).mean():.2f} "
          f"({dropped} apariciones de disciplinas fuera de las {len(classes)} clases, ignoradas)")

    rep, su_best = best_tfidf()
    print(f"TF-IDF con la configuración ganadora: {rep}")
    x = tfidf_split(load_texts(), masks, **rep)

    # --- 1. Etiqueta única: una disciplina y con umbral ----------------------------
    systems: dict[str, dict] = {}
    thresholds: dict[str, float] = {}
    curves: dict[str, tuple[pd.DataFrame, float]] = {}
    clf = build_estimator(su_best["model"], su_best["params"], dense=False).fit(x["train"], ys["train"])
    su_scores = {s: clf.decision_function(x[s]) for s in ("val", "test")}
    systems["su_svm_top1"] = {s: single_to_matrix(su_scores[s].argmax(1), len(classes)) for s in su_scores}
    thr, curve = choose_threshold(su_scores["val"], ym["val"], THRESHOLD_GRID["margin"])
    systems["su_svm_thr"] = {s: predict_sets(su_scores[s], thr) for s in su_scores}
    thresholds["su_svm_thr"], curves["su_svm_thr"] = thr, (curve, thr)

    ft = {s: config.PROCESSED_DIR / f"finetune_probs_{s}.npy" for s in ("val", "test")}
    if all(p.exists() for p in ft.values()):
        probs = {s: np.load(p) for s, p in ft.items()}
        systems["su_ft_top1"] = {s: single_to_matrix(probs[s].argmax(1), len(classes)) for s in probs}
        thr, curve = choose_threshold(probs["val"], ym["val"], THRESHOLD_GRID["proba"])
        systems["su_ft_thr"] = {s: predict_sets(probs[s], thr) for s in probs}
        thresholds["su_ft_thr"], curves["su_ft_thr"] = thr, (curve, thr)
    else:
        print("Aviso: no hay probabilidades del fine-tuning; se evalúa sin él.")

    # --- 2. Multietiqueta: búsqueda en validación ----------------------------------
    grid = QUICK_GRID if args.quick else GRID
    jobs = [(m, p) for m, ps in grid.items() for p in ps]
    print(f"Entrenando {len(jobs)} configuraciones multietiqueta (39 clasificadores binarios cada una)...")
    fits = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(fit_config)(m, p, x, ym["train"], ym["val"]) for m, p in jobs)
    selection = pd.DataFrame([{"model": f["model"], **f["params"], "threshold": f["threshold"],
                               **{f"val_{k}": v for k, v in f["val"].items()}} for f in fits])
    selection.to_csv(config.RESULTS_DIR / "multilabel_selection.csv", index=False)
    print(selection.round(4).to_string(index=False))
    best_ml = {}
    for model in grid:
        f = max((f for f in fits if f["model"] == model), key=lambda f: f["val"]["macro_f1"])
        key = f"ml_{model}"
        systems[key] = {s: predict_sets(f["scores"][s], f["threshold"]) for s in ("val", "test")}
        thresholds[key], curves[key] = f["threshold"], (f["curve"], f["threshold"])
        best_ml[key] = {"params": f["params"], "threshold": f["threshold"], "val": f["val"]}

    # --- 3. Test: métricas con intervalos y diferencias pareadas -------------------
    val = {k: ml_scores(ym["val"], v["val"]) for k, v in systems.items()}
    reference = max(val, key=lambda k: val[k]["macro_f1"])
    print(f"Sistema de referencia (mejor macro-F1 en validación): {LABELS[reference]}")
    print(f"Bootstrap con {args.n_boot} remuestreos del test...")
    # Pares comparados: la referencia frente a cada sistema y, para separar los dos
    # efectos, cada modelo de etiqueta única con umbral frente al mismo modelo con
    # una sola disciplina.
    pairs = [(reference, k) for k in systems if k != reference]
    pairs += [(f"su_{m}_thr", f"su_{m}_top1") for m in ("svm", "ft") if f"su_{m}_thr" in systems]
    ci, diffs = bootstrap_ml(ym["test"], {k: v["test"] for k, v in systems.items()}, pairs,
                             n_boot=args.n_boot, seed=config.SEED)
    ci.insert(1, "label", ci["system"].map(LABELS))
    ci.insert(2, "val_macro_f1", ci["system"].map(lambda k: val[k]["macro_f1"]))
    ci.insert(3, "threshold", ci["system"].map(thresholds))
    ci = ci.sort_values("macro_f1", ascending=False)
    ci.to_csv(config.RESULTS_DIR / "multilabel_test.csv", index=False)
    diffs.insert(2, "label_a", diffs["a"].map(LABELS))
    diffs.insert(3, "label_b", diffs["b"].map(LABELS))
    diffs.to_csv(config.RESULTS_DIR / "multilabel_significance.csv", index=False)

    pc = pd.DataFrame({"class": names, "support": ym["test"].sum(axis=0)})
    for k, v in systems.items():
        pc[k] = per_class_f1(ym["test"], v["test"])
    pc.to_csv(config.RESULTS_DIR / "multilabel_per_class.csv", index=False)

    # Acierto de la disciplina más probable dentro del conjunto real, para enlazar
    # con la "accuracy con cualquier etiqueta" del análisis de errores.
    top1_any = {k: float((ym["test"] & systems[k.replace("_thr", "_top1")]["test"]).any(axis=1).mean())
                for k in ("su_svm_top1", "su_ft_top1") if k in systems}
    summary = {"reference": reference, "mean_true_labels_test": float(ym["test"].sum(1).mean()),
               "dropped_label_occurrences": dropped, "tfidf": {k: list(v) if isinstance(v, tuple) else v
                                                               for k, v in rep.items()},
               "thresholds": thresholds, "best_multilabel": best_ml, "top1_in_true_set": top1_any}
    with open(config.RESULTS_DIR / "multilabel_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_thresholds({k: curves[k] for k in ("su_svm_thr", "ml_linsvc", "ml_logreg") if k in curves})
    plot_per_class(pc, "su_svm_top1", reference)
    plot_cardinality(ym["test"], {k: systems[k]["test"] for k in ("su_svm_thr", reference) if k in systems})

    cols = ["label", "val_macro_f1", "threshold", "macro_f1", "macro_f1_lo", "macro_f1_hi",
            "micro_f1", "samples_f1", "subset_accuracy", "mean_labels"]
    print("\nResultados en test (todas las disciplinas del proyecto como objetivo):")
    print(ci[cols].round(3).to_string(index=False))
    print(f"\nDisciplinas reales por proyecto en test: {summary['mean_true_labels_test']:.2f}")
    print("\nDiferencias pareadas (a − b):")
    for m in ("macro_f1", "micro_f1", "subset_accuracy"):
        print(f"\n  {m}")
        print(diffs[["label_a", "label_b", f"diff_{m}", f"diff_{m}_lo", f"diff_{m}_hi",
                     f"significant_{m}"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

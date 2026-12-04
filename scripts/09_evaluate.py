"""Evaluación final en test de todos los modelos seleccionados.

Es el único paso que usa el test, y lo usa una sola vez:
1. Reentrena con train la mejor configuración de cada representación y modelo
   (elegida antes en validación) y predice test. El fine-tuning ya guardó sus
   probabilidades de test con los pesos de su mejor época de validación.
2. Calcula macro-F1, accuracy y weighted-F1 con intervalos de confianza al 95 %
   por bootstrap, y compara cada sistema con el de referencia (el mejor en
   validación, no en test) mediante bootstrap pareado.
3. Desglose por clase, matriz de confusión y análisis de errores del sistema
   de referencia: ¿se confunden categorías hermanas de la taxonomía? ¿la clase
   predicha era una de las categorías descartadas del proyecto?
4. Nivel 1: reentrena la mejor configuración de cada representación con las 6
   clases de nivel 1 y compara el ranking de las representaciones.

Entrada : data/processed/*, results/sklearn_best.json, results/mlp_best.json,
          data/processed/finetune_probs_{val,test}.npy (opcional)
Salida  : results/test_*.csv, results/per_class_f1.csv, results/level1_results.csv,
          results/top_confusions.csv, results/error_analysis.json
          figures/test_comparison.png, figures/per_class_f1.png,
          figures/confusion_matrix.png, figures/level1_vs_level2.png

Uso:  python scripts/09_evaluate.py [--n-boot 1000] [--n-jobs 8]
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.patches import Patch
from tqdm import tqdm

from cordis import config, plots
from cordis.contextual import pick_device
from cordis.data import load_dataset
from cordis.evaluation import bootstrap, error_breakdown, macro_f1_fast, top_confusions
from cordis.models import build_estimator, dense_split, load_texts, scores, tfidf_split
from cordis.nn import TrainConfig, predict_proba, train_mlp

REP_LABELS = {"tfidf": "TF-IDF", "w2v_mean": "Word2Vec (media)",
              "w2v_tfidf": "Word2Vec (media TF-IDF)", "roberta": "RoBERTa congelado",
              "finetune": "RoBERTa fine-tuning"}
REP_GROUP = {"tfidf": "TF-IDF", "w2v_mean": "Word2Vec", "w2v_tfidf": "Word2Vec",
             "roberta": "RoBERTa congelado"}
MODEL_LABELS = {"linsvc": "SVM lineal", "logreg": "Regresión logística", "mlp": "Red (PyTorch)",
                "finetune": "fine-tuning"}


# ----------------------------------------------------------------------------
# Representaciones y entrenamiento de los sistemas
# ----------------------------------------------------------------------------
def get_features(rep: str, rep_params: dict, masks: dict, texts, cache: dict) -> dict:
    """Representación de entrada de cada partición, ajustada solo con train."""
    key = (rep, json.dumps(rep_params, sort_keys=True))
    if key not in cache:
        if rep == "tfidf":
            params = {**rep_params, "ngram_range": tuple(rep_params["ngram_range"])}
            cache[key] = tfidf_split(texts, masks, **params)
        else:
            cache[key] = dense_split(rep, masks)
    return cache[key]


def fit_sklearn(model: str, params: dict, x: dict, y_train: np.ndarray, dense: bool) -> dict:
    """Entrena un clasificador de scikit-learn con train y predice validación y test."""
    clf = build_estimator(model, params, dense).fit(x["train"], y_train)
    return {s: clf.predict(x[s]) for s in ("val", "test")}


def fit_mlp(cfg_dict: dict, x: dict, y_train: np.ndarray, y_val: np.ndarray,
            n_classes: int, device) -> dict:
    """Reentrena la red con su configuración ganadora (misma semilla) y predice val y test."""
    cfg = TrainConfig(**{**cfg_dict, "hidden": tuple(cfg_dict["hidden"])})
    res = train_mlp(x["train"], y_train, x["val"], y_val, n_classes, cfg, device)
    return {s: predict_proba(res.model, x[s], device).argmax(1) for s in ("val", "test")}


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def plot_comparison(table: pd.DataFrame, baseline_f1: float) -> None:
    """Macro-F1 en test de cada sistema con su intervalo de confianza al 95 %."""
    t = table.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.hlines(y, t["macro_f1_lo"], t["macro_f1_hi"], color=plots.SEQUENTIAL, lw=2)
    ax.plot(t["macro_f1"], y, "o", color=plots.SEQUENTIAL, ms=8, markeredgecolor="white", markeredgewidth=2)
    for yi, (v, hi) in enumerate(zip(t["macro_f1"], t["macro_f1_hi"])):
        ax.text(hi + 0.004, yi, f"{v:.3f}", va="center", fontsize=8.5, color=plots.TEXT_2)
    ax.axvline(baseline_f1, color=plots.TEXT_2, ls="--", lw=1)
    ax.text(baseline_f1 + 0.004, len(t) - 1, " clase mayoritaria", va="center", fontsize=8, color=plots.TEXT_2)
    ax.set_yticks(y, t["label"])
    ax.set_xlabel("Macro-F1 en test (IC 95 % por bootstrap)")
    ax.set_title("Comparativa de sistemas en test (nivel 2, 39 clases)")
    ax.grid(axis="y", visible=False)
    plots.save(fig, "test_comparison.png")


def plot_per_class(pc: pd.DataFrame, system_label: str) -> None:
    """F1 por clase del sistema de referencia, coloreado por área de nivel 1."""
    p = pc.sort_values("f1")
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(p["class"], p["f1"], color=[plots.L1_COLORS[a] for a in p["l1"]], height=0.75)
    for yi, (v, n) in enumerate(zip(p["f1"], p["support"])):
        ax.text(v + 0.01, yi, f"{v:.2f}  (n={n})", va="center", fontsize=7.5, color=plots.TEXT_2)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1 en test")
    ax.set_title(f"F1 por clase — {system_label}")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=plots.L1_COLORS[k], label=k) for k in plots.L1_ORDER],
              title="Área (nivel 1)", loc="lower right", fontsize=8, title_fontsize=8.5)
    plots.save(fig, "per_class_f1.png")


def plot_confusion(y_true, y_pred, names, l1_of, system_label: str) -> None:
    """Matriz de confusión normalizada por fila, con las clases agrupadas por nivel 1."""
    order = sorted(range(len(names)), key=lambda c: (plots.L1_ORDER.index(l1_of[c]), names[c]))
    k = len(names)
    cm = np.zeros((k, k))
    np.add.at(cm, (y_true, y_pred), 1)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm = cm[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), [names[c] for c in order], rotation=90, fontsize=7)
    ax.set_yticks(range(k), [names[c] for c in order], fontsize=7)
    ax.grid(False)
    # Líneas que separan las áreas de nivel 1: los errores dentro de un bloque son entre hermanas
    groups = [l1_of[c] for c in order]
    for i in range(1, k):
        if groups[i] != groups[i - 1]:
            ax.axhline(i - 0.5, color=plots.TEXT, lw=0.8)
            ax.axvline(i - 0.5, color=plots.TEXT, lw=0.8)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(f"Matriz de confusión normalizada por fila — {system_label}")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="Proporción de la clase real")
    plots.save(fig, "confusion_matrix.png")


def plot_levels(lv: pd.DataFrame) -> None:
    """Macro-F1 en nivel 2 y en nivel 1 de la mejor configuración de cada representación."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, col, title in ((axes[0], "l2", "Nivel 2 (39 clases)"), (axes[1], "l1", "Nivel 1 (6 clases)")):
        d = lv.sort_values("l2")
        y = np.arange(len(d))
        ax.hlines(y, d[f"{col}_lo"], d[f"{col}_hi"], color=plots.SEQUENTIAL, lw=2)
        ax.plot(d[col], y, "o", color=plots.SEQUENTIAL, ms=8, markeredgecolor="white", markeredgewidth=2)
        ax.set_yticks(y, d["group"])
        ax.set_title(title)
        ax.set_xlabel("Macro-F1 en test (IC 95 %)")
        ax.grid(axis="y", visible=False)
    plots.save(fig, "level1_vs_level2.png")


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    config.ensure_dirs()
    config.set_seed()
    plots.setup()
    device = pick_device()

    ds = load_dataset()
    masks = {s: (ds["split"] == s).to_numpy() for s in ("train", "val", "test")}
    classes = np.sort(ds["label_l2"].astype(int).unique())
    code_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([code_to_idx[c] for c in ds["label_l2"].astype(int)])
    names = [ds.loc[ds["label_l2"] == c, "label_l2_name"].iloc[0] for c in classes]
    l1_of = [ds.loc[ds["label_l2"] == c, "label_l1_name"].iloc[0] for c in classes]
    l1_names = plots.L1_ORDER
    parent = np.array([l1_names.index(a) for a in l1_of])  # clase de nivel 2 -> índice de nivel 1
    y1 = parent[y]
    ys = {s: y[m] for s, m in masks.items()}
    y1s = {s: y1[m] for s, m in masks.items()}
    all_l2_test = [{code_to_idx[c] for c in lst if c in code_to_idx}
                   for lst in ds.loc[masks["test"], "all_l2"]]

    sk_best = json.loads((config.RESULTS_DIR / "sklearn_best.json").read_text(encoding="utf-8"))
    mlp_best = json.loads((config.RESULTS_DIR / "mlp_best.json").read_text(encoding="utf-8"))
    texts = load_texts()
    cache: dict = {}

    # --- 1. Predicciones de todos los sistemas ---------------------------------
    systems: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    majority = np.bincount(ys["train"]).argmax()
    systems["baseline"] = {s: np.full(masks[s].sum(), majority) for s in ("val", "test")}
    meta["baseline"] = {"rep": "-", "model": "baseline", "label": "Clase mayoritaria (baseline)"}

    print("Reentrenando los modelos de scikit-learn con sus mejores hiperparámetros...")
    jobs = []
    for b in sk_best:
        x = get_features(b["representation"], b["rep_params"], masks, texts, cache)
        key = f"{b['representation']}|{b['model']}"
        meta[key] = {"rep": b["representation"], "model": b["model"], "rep_params": b["rep_params"],
                     "params": b["params"],
                     "label": f"{REP_LABELS[b['representation']]} + {MODEL_LABELS[b['model']]}"}
        jobs.append((key, b["model"], b["params"], x, b["representation"] != "tfidf"))
    preds = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(fit_sklearn)(m, p, x, classes[ys["train"]], d) for _, m, p, x, d in jobs)
    for (key, *_), pr in zip(jobs, preds):
        systems[key] = {s: np.array([code_to_idx[c] for c in pr[s]]) for s in pr}

    print("Reentrenando las redes con su mejor configuración...")
    for b in tqdm(mlp_best, desc="Redes"):
        x = get_features(b["representation"], b.get("rep_params", {}), masks, texts, cache)
        key = f"{b['representation']}|mlp"
        meta[key] = {"rep": b["representation"], "model": "mlp", "rep_params": b.get("rep_params", {}),
                     "params": b["config"],
                     "label": f"{REP_LABELS[b['representation']]} + {MODEL_LABELS['mlp']}"}
        systems[key] = fit_mlp(b["config"], x, ys["train"], ys["val"], len(classes), device)

    ft = {s: config.PROCESSED_DIR / f"finetune_probs_{s}.npy" for s in ("val", "test")}
    if all(p.exists() for p in ft.values()):
        systems["finetune|finetune"] = {s: np.load(p).argmax(1) for s, p in ft.items()}
        meta["finetune|finetune"] = {"rep": "finetune", "model": "finetune",
                                     "label": "RoBERTa + fine-tuning"}
    else:
        print("Aviso: no hay probabilidades del fine-tuning; se evalúa sin él.")

    # --- 2. Métricas con intervalos y significancia -------------------------------
    val_f1 = {k: scores(ys["val"], v["val"])["macro_f1"] for k, v in systems.items()}
    reference = max((k for k in systems if k != "baseline"), key=lambda k: val_f1[k])
    print(f"Sistema de referencia (mejor en validación): {meta[reference]['label']}")
    print(f"Bootstrap con {args.n_boot} remuestreos del test...")
    ci, diffs = bootstrap(ys["test"], {k: v["test"] for k, v in systems.items()}, len(classes),
                          reference, n_boot=args.n_boot, seed=config.SEED)
    ci["label"] = ci["system"].map(lambda k: meta[k]["label"])
    ci["val_macro_f1"] = ci["system"].map(val_f1)
    ci["test_weighted_f1"] = ci["system"].map(lambda k: scores(ys["test"], systems[k]["test"])["weighted_f1"])
    ci = ci.sort_values("macro_f1", ascending=False)
    ci.round(4).to_csv(config.RESULTS_DIR / "test_results.csv", index=False)
    diffs["label"] = diffs["system"].map(lambda k: meta[k]["label"])
    diffs.round(4).to_csv(config.RESULTS_DIR / "test_significance.csv", index=False)
    half_width = float(((ci["macro_f1_hi"] - ci["macro_f1_lo"]) / 2).median())
    diff_half_width = float(((diffs["diff_hi"] - diffs["diff_lo"]) / 2).median())
    plot_comparison(ci[ci["system"] != "baseline"], float(ci.loc[ci["system"] == "baseline", "macro_f1"].iloc[0]))

    # --- 3. Desglose por clase y análisis de errores -----------------------------
    yt, yp = ys["test"], systems[reference]["test"]
    support = np.bincount(yt, minlength=len(classes))
    f1_class = []
    for c in range(len(classes)):
        tp = np.sum((yt == c) & (yp == c))
        denom = support[c] + np.sum(yp == c)
        f1_class.append(2 * tp / denom if denom else 0.0)
    pc = pd.DataFrame({"class": names, "l1": l1_of, "support": support,
                       "precision": [np.sum((yt == c) & (yp == c)) / max(np.sum(yp == c), 1) for c in range(len(classes))],
                       "recall": [np.sum((yt == c) & (yp == c)) / max(support[c], 1) for c in range(len(classes))],
                       "f1": f1_class}).round(4)
    pc.sort_values("f1", ascending=False).to_csv(config.RESULTS_DIR / "per_class_f1.csv", index=False)
    plot_per_class(pc, meta[reference]["label"])
    plot_confusion(yt, yp, names, l1_of, meta[reference]["label"])
    top_confusions(yt, yp, names, parent).to_csv(config.RESULTS_DIR / "top_confusions.csv", index=False)
    errors = {k: error_breakdown(yt, systems[k]["test"], parent, all_l2_test)
              for k in systems if k != "baseline"}

    # --- 4. Nivel 1: mejor configuración de cada representación -------------------
    print("Nivel 1: reentrenando la mejor configuración de cada representación...")
    best_by_group: dict[str, str] = {}
    for k in systems:
        if k == "baseline" or meta[k]["rep"] == "finetune":
            continue
        g = REP_GROUP[meta[k]["rep"]]
        if g not in best_by_group or val_f1[k] > val_f1[best_by_group[g]]:
            best_by_group[g] = k
    level_rows = []
    rng = np.random.default_rng(config.SEED)
    boot_idx = [rng.integers(0, len(yt), len(yt)) for _ in range(args.n_boot)]

    def ci_of(y_true, y_pred, k):
        vals = [macro_f1_fast(y_true[i], y_pred[i], k) for i in boot_idx]
        return macro_f1_fast(y_true, y_pred, k), np.percentile(vals, 2.5), np.percentile(vals, 97.5)

    for g, k in best_by_group.items():
        m = meta[k]
        x = get_features(m["rep"], m.get("rep_params", {}), masks, texts, cache)
        if m["model"] == "mlp":
            p1 = fit_mlp(m["params"], x, y1s["train"], y1s["val"], len(l1_names), device)["test"]
        else:
            p1 = fit_sklearn(m["model"], m["params"], x, y1s["train"], m["rep"] != "tfidf")["test"]
        l2 = ci_of(yt, systems[k]["test"], len(classes))
        l1 = ci_of(y1s["test"], p1, len(l1_names))
        mapped = ci_of(y1s["test"], parent[systems[k]["test"]], len(l1_names))
        level_rows.append({"group": g, "system": m["label"], "l2": l2[0], "l2_lo": l2[1], "l2_hi": l2[2],
                           "l1": l1[0], "l1_lo": l1[1], "l1_hi": l1[2],
                           "l1_from_l2_predictions": mapped[0]})
    if "finetune|finetune" in systems:
        k = "finetune|finetune"
        l2 = ci_of(yt, systems[k]["test"], len(classes))
        mapped = ci_of(y1s["test"], parent[systems[k]["test"]], len(l1_names))
        level_rows.append({"group": "RoBERTa fine-tuning", "system": meta[k]["label"],
                           "l2": l2[0], "l2_lo": l2[1], "l2_hi": l2[2],
                           "l1": mapped[0], "l1_lo": mapped[1], "l1_hi": mapped[2],
                           "l1_from_l2_predictions": mapped[0]})
    lv = pd.DataFrame(level_rows)
    lv.round(4).to_csv(config.RESULTS_DIR / "level1_results.csv", index=False)
    plot_levels(lv)

    summary = {"reference_system": meta[reference]["label"], "n_boot": args.n_boot,
               "median_ci_half_width_macro_f1": round(half_width, 4),
               "median_ci_half_width_paired_diff": round(diff_half_width, 4),
               "errors": {meta[k]["label"]: v for k, v in errors.items()}}
    with open(config.RESULTS_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    cols = ["label", "val_macro_f1", "macro_f1", "macro_f1_lo", "macro_f1_hi", "accuracy"]
    print("\nResultados en test (ordenados por macro-F1):")
    print(ci[cols].round(3).to_string(index=False))
    print(f"\nSemiancho típico del IC 95 % de la macro-F1: ±{half_width:.3f}; "
          f"de una diferencia pareada: ±{diff_half_width:.3f}")
    print("\nNivel 1 frente a nivel 2:")
    print(lv[["group", "l2", "l1", "l1_from_l2_predictions"]].round(3).to_string(index=False))
    print("\nErrores del sistema de referencia:", json.dumps(errors[reference], ensure_ascii=False))


if __name__ == "__main__":
    main()

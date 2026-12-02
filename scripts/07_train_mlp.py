"""Selección de hiperparámetros de la red neuronal (PyTorch) sobre validación.

Se entrena la red con cada representación (TF-IDF, Word2Vec con media simple,
Word2Vec con media ponderada y RoBERTa congelado) y cada combinación de la
rejilla, con parada temprana sobre la macro-F1 de validación. Para TF-IDF se
reutiliza la configuración del vectorizador que mejor funcionó con los
modelos de scikit-learn. El test no se usa.

Entrada : data/processed/*, results/sklearn_best.json
Salida  : results/mlp_selection.csv, results/mlp_best.json, results/mlp_history.csv
          figures/mlp_learning_curves.png

Uso:  python scripts/07_train_mlp.py [--quick]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cordis import config, plots
from cordis.contextual import pick_device
from cordis.data import load_dataset
from cordis.models import dense_split, load_texts, tfidf_split
from cordis.nn import TrainConfig, train_mlp

REPRESENTATIONS = ["tfidf", "w2v_mean", "w2v_tfidf", "roberta"]
REP_LABELS = {"tfidf": "TF-IDF", "w2v_mean": "Word2Vec (media)",
              "w2v_tfidf": "Word2Vec (media TF-IDF)", "roberta": "RoBERTa congelado"}

# Segunda ronda: en la primera (capas de 256 y 512), las redes sobre vectores densos
# tenían el óptimo en la capa más grande, así que se añaden una capa de 1024 y una
# arquitectura de dos capas ocultas.
GRID = [
    {"hidden": hidden, "dropout": dropout, "class_weighted": weighted}
    for hidden in ((256,), (512,), (1024,), (512, 256))
    for dropout in (0.2, 0.5) for weighted in (True, False)
]


def best_tfidf_params() -> dict:
    """Configuración de TF-IDF con mejor macro-F1 en validación según scikit-learn."""
    path = config.RESULTS_DIR / "sklearn_best.json"
    if not path.exists():
        raise FileNotFoundError("Falta results/sklearn_best.json: ejecuta antes 06_select_sklearn.py")
    best = [b for b in json.loads(path.read_text(encoding="utf-8")) if b["representation"] == "tfidf"]
    params = max(best, key=lambda b: b["val_macro_f1"])["rep_params"]
    params["ngram_range"] = tuple(params["ngram_range"])
    return params


def plot_curves(histories: dict[str, list[dict]]) -> None:
    """Curvas de aprendizaje de la mejor red de cada representación."""
    plots.setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for color, (rep, hist) in zip(plots.CATEGORICAL, histories.items()):
        h = pd.DataFrame(hist)
        axes[0].plot(h["epoch"], h["train_loss"], color=color, lw=2, label=REP_LABELS[rep])
        axes[1].plot(h["epoch"], h["val_macro_f1"], color=color, lw=2, label=REP_LABELS[rep])
        best = h.loc[h["val_macro_f1"].idxmax()]
        axes[1].plot(best["epoch"], best["val_macro_f1"], "o", color=color, ms=7,
                     markeredgecolor="white", markeredgewidth=2)
    axes[0].set_title("Pérdida en entrenamiento")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Entropía cruzada")
    axes[1].set_title("Macro-F1 en validación (punto = época elegida)")
    axes[1].set_xlabel("Época")
    axes[1].legend(fontsize=8.5, loc="lower right")
    plots.save(fig, "mlp_learning_curves.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="rejilla y épocas reducidas para probar")
    args = ap.parse_args()
    config.ensure_dirs()
    device = pick_device()
    print(f"Dispositivo: {device}")

    ds = load_dataset()
    masks = {s: (ds["split"] == s).to_numpy() for s in ("train", "val")}
    classes = np.sort(ds["label_l2"].astype(int).unique())
    y = np.searchsorted(classes, ds["label_l2"].astype(int).to_numpy())  # 0..38
    y_train, y_val = y[masks["train"]], y[masks["val"]]

    grid = GRID[:2] if args.quick else GRID
    tfidf_params = best_tfidf_params()
    print(f"TF-IDF con la configuración elegida en scikit-learn: {tfidf_params}")

    rows, best_rows, histories = [], [], {}
    for rep in REPRESENTATIONS:
        if rep == "tfidf":
            x = tfidf_split(load_texts(), masks, **tfidf_params)
            rep_params = {**tfidf_params, "ngram_range": list(tfidf_params["ngram_range"])}
        else:
            x = dense_split(rep, masks)
            rep_params = {}
        best = None
        for g in grid:
            cfg = TrainConfig(**g, max_epochs=3 if args.quick else 40)
            res = train_mlp(x["train"], y_train, x["val"], y_val, len(classes), cfg, device)
            row = {"representation": rep, "rep_params": json.dumps(rep_params),
                   "config": json.dumps({k: v for k, v in asdict(cfg).items() if k != "seed"}),
                   "best_epoch": res.best_epoch, "epochs_run": len(res.history),
                   "seconds": res.seconds,
                   **{f"val_{k}": round(v, 4) for k, v in res.best_val.items()}}
            rows.append(row)
            print(f"  {rep:9s} {g} -> macro-F1 {row['val_macro_f1']:.4f} "
                  f"(época {res.best_epoch}/{len(res.history)}, {res.seconds:.0f} s)")
            if best is None or row["val_macro_f1"] > best[0]["val_macro_f1"]:
                best = (row, res.history)
        best_rows.append(best[0])
        histories[rep] = best[1]

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "mlp_selection.csv", index=False)
    with open(config.RESULTS_DIR / "mlp_best.json", "w", encoding="utf-8") as f:
        json.dump([{**r, "rep_params": json.loads(r["rep_params"]), "config": json.loads(r["config"])}
                   for r in best_rows], f, indent=2, ensure_ascii=False)
    pd.concat([pd.DataFrame(h).assign(representation=rep) for rep, h in histories.items()]
              ).to_csv(config.RESULTS_DIR / "mlp_history.csv", index=False)
    plot_curves(histories)

    print("\nMejor red por representación (validación):")
    cols = ["representation", "config", "best_epoch", "val_macro_f1", "val_accuracy"]
    print(pd.DataFrame(best_rows)[cols].sort_values("val_macro_f1", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()

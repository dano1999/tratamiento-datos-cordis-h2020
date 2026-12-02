"""Fine-tuning de roberta-base para clasificar los resúmenes en las 39 clases de nivel 2.

Se entrena con train, se elige la mejor época por macro-F1 en validación y,
con esos pesos, se guardan las probabilidades de validación y de test para el
bloque de evaluación. Las métricas de test no se calculan ni se muestran aquí:
el test no interviene en ninguna decisión del entrenamiento.

Entrada : data/processed/dataset.parquet
Salida  : data/processed/finetune_probs_val.npy, data/processed/finetune_probs_test.npy
          results/finetune_history.csv, results/finetune_summary.json
          figures/finetune_curves.png

Uso:  python scripts/08_finetune.py [--epochs 4] [--batch-size 8] [--no-class-weights] [--limit N]
      (--limit usa solo N documentos por partición, para una prueba rápida)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cordis import config, plots
from cordis.contextual import pick_device
from cordis.data import load_dataset
from cordis.finetune import FinetuneConfig, encode, finetune, make_loader, predict_proba


def plot_curves(history: list[dict]) -> None:
    """Pérdida de entrenamiento y macro-F1 de validación por época."""
    plots.setup()
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(h["epoch"], h["train_loss"], color=plots.SEQUENTIAL, lw=2, marker="o", ms=8,
                 markeredgecolor="white", markeredgewidth=2)
    axes[0].set_title("Pérdida en entrenamiento")
    axes[0].set_xlabel("Época")
    axes[1].plot(h["epoch"], h["val_macro_f1"], color=plots.SEQUENTIAL, lw=2, marker="o", ms=8,
                 markeredgecolor="white", markeredgewidth=2)
    axes[1].set_title("Macro-F1 en validación")
    axes[1].set_xlabel("Época")
    for ax in axes:
        ax.set_xticks(h["epoch"])
    plots.save(fig, "finetune_curves.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--no-class-weights", action="store_true",
                    help="pérdida sin ponderar por clase (por si la ponderada resulta inestable)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    config.ensure_dirs()
    config.set_seed()
    cfg = FinetuneConfig(model_name=args.model, epochs=args.epochs, batch_size=args.batch_size,
                         grad_accum=args.grad_accum, lr=args.lr,
                         class_weighted=not args.no_class_weights)
    device = pick_device()
    print(f"Modelo: {cfg.model_name} | dispositivo: {device}")

    ds = load_dataset()
    classes = np.sort(ds["label_l2"].astype(int).unique())
    ds["y"] = np.searchsorted(classes, ds["label_l2"].astype(int).to_numpy())
    parts = {s: ds[ds["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        parts = {s: d.head(args.limit) for s, d in parts.items()}

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=len(classes))
    ids = {s: encode(d["summary"].fillna("").tolist(), tokenizer, cfg.max_length) for s, d in parts.items()}
    y = {s: d["y"].to_numpy() for s, d in parts.items()}
    pad = tokenizer.pad_token_id
    train_loader = make_loader(ids["train"], y["train"], pad, cfg.batch_size, shuffle=True, seed=cfg.seed)
    eval_loaders = {s: make_loader(ids[s], None, pad, 64, shuffle=False, seed=cfg.seed) for s in ("val", "test")}

    res = finetune(model, train_loader, eval_loaders["val"], y["train"], y["val"], len(classes), cfg, device)

    # Probabilidades con los pesos de la mejor época (el test solo se guarda, no se evalúa aquí)
    suffix = "" if not args.limit else "_limit"
    for s in ("val", "test"):
        np.save(config.PROCESSED_DIR / f"finetune_probs_{s}{suffix}.npy", predict_proba(model, eval_loaders[s], device))

    pd.DataFrame(res.history).to_csv(config.RESULTS_DIR / f"finetune_history{suffix}.csv", index=False)
    summary = {"config": asdict(cfg), "best_epoch": res.best_epoch,
               "best_val": {k: round(v, 4) for k, v in res.best_val.items()},
               "train_minutes": round(res.seconds / 60, 1), "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "n_train": len(y["train"]), "n_val": len(y["val"]), "n_test": len(y["test"])}
    with open(config.RESULTS_DIR / f"finetune_summary{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    if not args.limit:
        plot_curves(res.history)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

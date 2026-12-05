"""Calcula los embeddings contextuales de los resúmenes con un Transformer congelado.

Se usa el texto original, sin el preprocesamiento de TF-IDF y Word2Vec: el
Transformer necesita las frases completas para interpretar cada palabra según
su contexto.

Entrada : data/processed/dataset.parquet
Salida  : data/processed/emb_<modelo>.npy   (una fila por proyecto, mismo orden que el dataset)
          results/contextual_summary_<modelo>.json
          figures/contextual_token_lengths.png

Uso:  python scripts/05_contextual_embeddings.py [--model roberta-base] [--batch-size 32]
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from cordis import config, plots
from cordis.contextual import embed_documents, load_frozen, pick_device, token_lengths
from cordis.data import load_dataset


def slug(model_name: str) -> str:
    """Nombre de fichero a partir del nombre del modelo (p. ej. org/modelo-x.y -> modelo-x_y)."""
    return model_name.split("/")[-1].replace(".", "_")


def plot_lengths(lengths: np.ndarray, limit: int, model_name: str) -> None:
    """Histograma de la longitud en tokens, con el límite del modelo marcado."""
    plots.setup()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(np.minimum(lengths, 800), bins=np.arange(0, 820, 20), color=plots.SEQUENTIAL,
            edgecolor="white", linewidth=0.5)
    ax.axvline(limit, color=plots.TEXT, lw=1.2, ls="--")
    pct = 100 * (lengths > limit).mean()
    ax.text(limit + 10, ax.get_ylim()[1] * 0.9, f"límite del modelo ({limit} tokens)\n"
            f"lo superan el {pct:.1f} %", fontsize=8.5)
    ax.set_xlabel("Tokens por resumen (≥800 agrupados al final)")
    ax.set_ylabel("Nº de proyectos")
    ax.set_title(f"Longitud de los resúmenes según el tokenizador de {model_name}")
    ax.grid(axis="x", visible=False)
    plots.save(fig, "contextual_token_lengths.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    config.ensure_dirs()
    config.set_seed()

    ds = load_dataset()
    texts = ds["summary"].fillna("").tolist()
    device = pick_device()
    print(f"Modelo: {args.model} | dispositivo: {device}")
    tokenizer, model = load_frozen(args.model)

    lengths = token_lengths(texts, tokenizer)
    limit = args.max_length - 2
    print(f"Tokens por resumen: mediana {np.median(lengths):.0f}, máximo {lengths.max()}, "
          f"superan {limit}: {(lengths > limit).sum()} ({100 * (lengths > limit).mean():.2f} %)")
    plot_lengths(lengths, limit, args.model)

    vecs, info = embed_documents(texts, tokenizer, model, batch_size=args.batch_size,
                                 max_length=args.max_length, device=device)
    name = slug(args.model)
    np.save(config.PROCESSED_DIR / f"emb_{name}.npy", vecs)

    info.update({
        "model": args.model,
        "pooling": "media de los tokens del texto (sin <s> ni </s>)",
        "long_documents": "trozos consecutivos de hasta 510 tokens; media sobre todos los tokens",
        "token_lengths": {k: round(float(v), 1) for k, v in
                          zip(["min", "p25", "median", "p75", "p95", "max"],
                              np.percentile(lengths, [0, 25, 50, 75, 95, 100]))},
        "embedding_dim": int(vecs.shape[1]),
    })
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    with open(config.RESULTS_DIR / f"contextual_summary_{name}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\nGuardado en data/processed/emb_{name}.npy")


if __name__ == "__main__":
    main()

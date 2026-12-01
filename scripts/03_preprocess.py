"""Lematiza los resúmenes con spaCy y guarda los tokens para no repetir el proceso.

Entrada : data/processed/dataset.parquet
Salida  : data/processed/tokens.parquet  (projectID, split, tokens)
          results/preprocess_summary.json, results/preprocess_examples.md

Uso:  python scripts/03_preprocess.py [--n-process 4]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from cordis import config
from cordis.data import load_dataset
from cordis.preprocess import MIN_TOKEN_LEN, SPACY_MODEL, tokenize_corpus

TOKENS_PARQUET = config.PROCESSED_DIR / "tokens.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-process", type=int, default=4,
                    help="procesos de spaCy en paralelo (1 = sin paralelismo)")
    args = ap.parse_args()
    config.ensure_dirs()

    ds = load_dataset()
    print(f"Lematizando {len(ds)} resúmenes con {SPACY_MODEL} ({args.n_process} procesos)...")
    t0 = time.time()
    tokens = list(tokenize_corpus(ds["summary"].tolist(), n_process=args.n_process))
    elapsed = time.time() - t0
    print(f"Hecho en {elapsed / 60:.1f} min")

    out = pd.DataFrame({"projectID": ds["projectID"], "split": ds["split"], "tokens": tokens})
    out.to_parquet(TOKENS_PARQUET, index=False)

    n_tok = out["tokens"].map(len)
    n_words = ds["summary_words"]
    train_tokens = out.loc[out["split"] == "train", "tokens"]
    vocab_train = {t for toks in train_tokens for t in toks}
    summary = {
        "spacy_model": SPACY_MODEL,
        "min_token_len": MIN_TOKEN_LEN,
        "seconds": round(elapsed, 1),
        "tokens_per_doc": {k: round(float(v), 1) for k, v in n_tok.describe().items()},
        "pct_tokens_kept": round(float(100 * n_tok.sum() / n_words.sum()), 1),
        "docs_without_tokens": int((n_tok == 0).sum()),
        "train_vocab_size_raw": len(vocab_train),
    }
    with open(config.RESULTS_DIR / "preprocess_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Dos ejemplos de entrenamiento, antes y después, para el informe
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(np.flatnonzero((ds["split"] == "train").to_numpy()), 2, replace=False)
    lines = ["# Ejemplos de preprocesamiento (partición de entrenamiento)\n"]
    for i in idx:
        lines.append(f"## {ds.at[i, 'title']}\n\n**Original** ({ds.at[i, 'summary_words']} palabras):\n\n"
                     f"> {ds.at[i, 'summary'][:600]}…\n\n"
                     f"**Tras el preprocesamiento** ({len(tokens[i])} tokens):\n\n"
                     f"> {' '.join(tokens[i][:80])} …\n")
    (config.RESULTS_DIR / "preprocess_examples.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nGuardado en {TOKENS_PARQUET}")


if __name__ == "__main__":
    main()

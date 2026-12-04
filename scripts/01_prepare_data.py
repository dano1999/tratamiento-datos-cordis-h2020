"""Construye la variable objetivo y la partición train/val/test.

Entrada : data/raw/projects.xlsx, data/raw/SciVocCodes.xlsx
Salida  : data/processed/dataset.parquet   (todo lo demás parte de aquí)
          results/labels_l2.csv, results/labels_l1.csv, results/split_sizes.csv

Uso:  python scripts/01_prepare_data.py [--rule first_valid|first_code]
"""
from __future__ import annotations

import argparse
import json

from cordis import config
from cordis.data import build_dataset, load_taxonomy, majority_label_change


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="first_valid", choices=["first_valid", "first_code"])
    args = ap.parse_args()

    config.ensure_dirs()
    print("Leyendo Excel (puede tardar ~1 min)...")
    ds, full = build_dataset(rule=args.rule)

    n_total = len(full)
    n_kept = len(ds)
    print(f"Proyectos totales      : {n_total}")
    print(f"Con etiqueta válida    : {n_kept}  ({100 * n_kept / n_total:.2f} %)  [regla={args.rule}]")
    print(f"Clases nivel 2 / nivel 1: {ds.label_l2.nunique()} / {ds.label_l1.nunique()}")

    # Cifras de control que da el enunciado para comprobar la etiqueta
    same_l2 = ds["all_l2"].map(len).eq(1).mean()
    same_l1 = ds["all_l1"].map(len).eq(1).mean()
    print(f"Proyectos con un único nivel 2: {100 * same_l2:.1f} %  (enunciado: ~32 %)")
    print(f"Proyectos con un único nivel 1: {100 * same_l1:.1f} %  (enunciado: ~47 %)")
    change_l2, change_l1 = majority_label_change(full[full["label_l2"].notna()], load_taxonomy())
    print(f"Etiquetas que cambian con la regla de la mayoría: nivel 2 {100 * change_l2:.1f} %, "
          f"nivel 1 {100 * change_l1:.1f} %  (enunciado: ~12 % en ambos)")

    maj = ds.label_l2_name.value_counts(normalize=True)
    print(f"Baseline clase mayoritaria ('{maj.index[0]}'): accuracy = {maj.iloc[0]:.3f}")

    sizes = ds["split"].value_counts().reindex(["train", "val", "test"])
    print("Tamaños de partición:\n" + sizes.to_string())

    ds.to_parquet(config.DATASET_PARQUET, index=False)
    (ds.groupby(["label_l2", "label_l2_name", "label_l1_name"]).size()
       .rename("n").reset_index().sort_values("n", ascending=False)
       .to_csv(config.RESULTS_DIR / "labels_l2.csv", index=False))
    (ds.groupby(["label_l1", "label_l1_name"]).size()
       .rename("n").reset_index().sort_values("n", ascending=False)
       .to_csv(config.RESULTS_DIR / "labels_l1.csv", index=False))
    sizes.rename("n").to_csv(config.RESULTS_DIR / "split_sizes.csv")
    with open(config.RESULTS_DIR / "prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump({"rule": args.rule, "n_total": n_total, "n_kept": n_kept,
                   "pct_kept": round(100 * n_kept / n_total, 2),
                   "pct_single_l2": round(100 * same_l2, 1),
                   "pct_single_l1": round(100 * same_l1, 1),
                   "pct_majority_change_l2": round(100 * change_l2, 1),
                   "pct_majority_change_l1": round(100 * change_l1, 1),
                   "splits": sizes.to_dict()}, f, indent=2)
    print(f"\nGuardado en {config.DATASET_PARQUET}")


if __name__ == "__main__":
    main()

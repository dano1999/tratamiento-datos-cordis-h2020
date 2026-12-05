"""Análisis exploratorio del conjunto de datos y de la variable objetivo.

Entrada : data/raw/projects.xlsx (descripción general) y data/processed/dataset.parquet
Salida  : figures/eda_*.png  y  results/eda_*.{csv,json,md}

Las estadísticas de vocabulario (términos frecuentes, nube de palabras,
términos por área) y los ejemplos por área y por disciplina se calculan solo con
entrenamiento. Las distribuciones de etiquetas, longitudes, años y países, y
la lista de resúmenes muy cortos, usan todo el dataset: son descriptivas y no
se ajusta nada con ellas.

Uso:  python scripts/02_eda.py
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from cordis import config, plots
from cordis.data import get_split, load_dataset, load_raw_projects

plots.setup()

config.ensure_dirs()
R = config.RESULTS_DIR
out: dict = {}

# -----------------------------------------------------------------------------
# 1. Descripción general del fichero original
# -----------------------------------------------------------------------------
raw = load_raw_projects()
overview = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_missing": raw.isna().sum(),
    "pct_missing": (100 * raw.isna().mean()).round(2),
    "n_unique": raw.nunique(),
})
overview.index.name = "column"
overview.to_csv(R / "eda_overview.csv")
out["raw_rows"], out["raw_cols"] = raw.shape
print(f"Fichero original: {raw.shape[0]} filas x {raw.shape[1]} columnas")
print(overview.to_string())

ds = load_dataset()
train = get_split(ds, "train")
out["dataset_rows"] = len(ds)

# -----------------------------------------------------------------------------
# 2. Variable objetivo: distribución, desbalance y baseline
# -----------------------------------------------------------------------------
def imbalance(counts: pd.Series) -> dict:
    """Medidas de desbalance de una distribución de clases y el baseline de la clase mayoritaria."""
    p = counts / counts.sum()
    k = len(counts)
    pmax = p.max()
    return {
        "n_classes": int(k),
        "max_class": counts.idxmax(), "max_n": int(counts.max()),
        "min_class": counts.idxmin(), "min_n": int(counts.min()),
        "ratio_max_min": round(float(counts.max() / counts.min()), 1),
        "normalized_entropy": round(float(-(p * np.log(p)).sum() / np.log(k)), 3),
        # Clasificador que predice siempre la clase mayoritaria:
        "baseline_accuracy": round(float(pmax), 4),
        "baseline_macro_f1": round(float(2 * pmax / (1 + pmax) / k), 4),
    }

c2 = ds["label_l2_name"].value_counts()
c1 = ds["label_l1_name"].value_counts()
out["imbalance_l2"] = imbalance(c2)
out["imbalance_l1"] = imbalance(c1)
print("\nNivel 2:", out["imbalance_l2"])
print("Nivel 1:", out["imbalance_l1"])

l2_to_l1 = ds.drop_duplicates("label_l2_name").set_index("label_l2_name")["label_l1_name"]

# Figura: 39 clases de nivel 2, coloreadas por su área de nivel 1
fig, ax = plt.subplots(figsize=(8, 10))
c2s = c2.sort_values()
colors = [plots.L1_COLORS[l2_to_l1[n]] for n in c2s.index]
ax.barh(c2s.index, c2s.values, color=colors, height=0.75)
for y, v in enumerate(c2s.values):
    ax.text(v + 25, y, f"{v:,}".replace(",", "."), va="center", fontsize=8, color=plots.TEXT_2)
ax.set_xlabel("Nº de proyectos")
ax.set_title("Distribución de la variable objetivo (nivel 2, 39 clases)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", labelsize=8.5)
ax.set_xlim(0, c2s.max() * 1.12)
ax.legend(handles=[Patch(color=plots.L1_COLORS[k], label=k) for k in plots.L1_ORDER],
          title="Área (nivel 1)", loc="lower right", fontsize=8.5, title_fontsize=9)
plots.save(fig, "eda_target_l2.png")

# Figura: 6 áreas de nivel 1
fig, ax = plt.subplots(figsize=(7, 3.2))
c1s = c1.reindex(plots.L1_ORDER)[::-1]
ax.barh(c1s.index, c1s.values, color=[plots.L1_COLORS[k] for k in c1s.index], height=0.7)
for y, v in enumerate(c1s.values):
    ax.text(v + 120, y, f"{v:,}".replace(",", ".") + f"  ({100 * v / c1.sum():.1f} %)",
            va="center", fontsize=8.5, color=plots.TEXT_2)
ax.set_xlim(0, c1s.max() * 1.3)
ax.set_xlabel("Nº de proyectos")
ax.set_title("Distribución de la variable objetivo (nivel 1, 6 clases)")
ax.grid(axis="y", visible=False)
plots.save(fig, "eda_target_l1.png")

# Figura: ambigüedad de la etiqueta (nº de categorías de nivel 2 distintas por proyecto)
out["n_l2_per_project"] = {str(k): int(v) for k, v in ds["all_l2"].map(len).value_counts().sort_index().items()}
n_l2 = ds["all_l2"].map(len).clip(upper=5)
dist = n_l2.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.bar([str(i) if i < 5 else "5+" for i in dist.index], dist.values, color=plots.SEQUENTIAL, width=0.65)
for x, v in enumerate(dist.values):
    ax.text(x, v + 150, f"{100 * v / len(ds):.1f} %", ha="center", fontsize=8.5, color=plots.TEXT_2)
ax.set_xlabel("Nº de categorías de nivel 2 distintas asociadas al proyecto")
ax.set_ylabel("Nº de proyectos")
ax.set_title("Solo un tercio de los proyectos tiene una única categoría de nivel 2")
ax.grid(axis="x", visible=False)
plots.save(fig, "eda_n_l2_per_project.png")

# -----------------------------------------------------------------------------
# 3. Longitud de los resúmenes
# -----------------------------------------------------------------------------
w = ds["summary_words"]
ch = ds["summary"].str.len()
out["summary_words"] = {k: round(float(v), 1) for k, v in w.describe().items()}
out["summary_chars"] = {k: round(float(v), 1) for k, v in ch.describe().items()}
out["pct_summaries_ge_1990_chars"] = round(float(100 * (ch >= 1990).mean()), 1)
out["pct_summaries_gt_2000_chars"] = round(float(100 * (ch > 2000).mean()), 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
ax = axes[0]
ax.hist(ch.clip(upper=2400), bins=np.arange(0, 2450, 50), color=plots.SEQUENTIAL,
        edgecolor="white", linewidth=0.5)
ax.axvline(2000, color=plots.TEXT, lw=1.2, ls="--")
ax.text(1960, ax.get_ylim()[1] * 0.92, "≈2.000 caracteres:\nposible límite del campo", fontsize=8.5, ha="right")
ax.set_xlabel("Caracteres por resumen (≥2.400 agrupados al final)")
ax.set_ylabel("Nº de proyectos")
ax.set_title("Longitud en caracteres")
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.hist(w.clip(upper=400), bins=np.arange(0, 410, 10), color=plots.SEQUENTIAL,
        edgecolor="white", linewidth=0.5)
ax.axvline(w.median(), color=plots.TEXT, lw=1.2, ls="--")
ax.text(w.median() - 8, ax.get_ylim()[1] * 0.92, f"mediana = {w.median():.0f}", fontsize=8.5, ha="right")
ax.set_xlabel("Palabras por resumen (≥400 agrupadas al final)")
ax.set_title("Longitud en palabras")
ax.grid(axis="x", visible=False)
plots.save(fig, "eda_summary_length.png")

# Resúmenes anómalamente cortos (ruido: a veces repiten el título o dicen solo "H2020")
short = ds[ds["summary_words"] < 30][["projectID", "title", "summary", "label_l2_name", "split"]]
short.to_csv(R / "eda_short_summaries.csv", index=False)
out["n_summaries_lt_30_words"] = int(len(short))

# -----------------------------------------------------------------------------
# 4. Proyectos por año de inicio y por país coordinador
# -----------------------------------------------------------------------------
yr = ds["start_year"].value_counts().sort_index()
out["projects_per_year"] = {str(k): int(v) for k, v in yr.items()}
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(yr.index.astype(str), yr.values, color=plots.SEQUENTIAL, width=0.65)
ax.set_xlabel("Año de inicio")
ax.set_ylabel("Nº de proyectos")
ax.set_title("Proyectos por año de inicio")
ax.grid(axis="x", visible=False)
plots.save(fig, "eda_projects_per_year.png")

ct = ds["coordinatorCountry"].value_counts()
out["n_coordinator_countries"] = int(ct.size)
top = ct.head(15)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.barh(top.index, top.values, color=plots.SEQUENTIAL, height=0.7)
for y, v in enumerate(top.values):
    ax.text(v + 40, y, f"{v:,}".replace(",", "."), va="center", fontsize=8, color=plots.TEXT_2)
ax.set_xlim(0, top.max() * 1.12)
ax.set_xlabel("Nº de proyectos")
ax.set_title(f"Top 15 países coordinadores (de {ct.size})")
ax.grid(axis="y", visible=False)
plots.save(fig, "eda_countries.png")

# -----------------------------------------------------------------------------
# 5. Vocabulario (solo train)
# -----------------------------------------------------------------------------
cv = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
                     lowercase=True, min_df=5)
X = cv.fit_transform(train["summary"])
vocab = np.array(cv.get_feature_names_out())
freq = np.asarray(X.sum(axis=0)).ravel()
order = np.argsort(freq)[::-1]
top_terms = pd.DataFrame({"term": vocab[order[:50]], "count": freq[order[:50]]})
top_terms.to_csv(R / "eda_top_terms.csv", index=False)
out["train_vocab_size_min_df5"] = int(len(vocab))

t = top_terms.head(30)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 7))
ax.barh(t["term"], t["count"], color=plots.SEQUENTIAL, height=0.7)
ax.set_xlabel("Frecuencia en train")
ax.set_title("30 términos más frecuentes (train, sin stopwords)")
ax.grid(axis="y", visible=False)
plots.save(fig, "eda_top_terms.png")

try:
    from wordcloud import WordCloud
    wc = WordCloud(width=1400, height=700, background_color="white", colormap="Blues",
                   max_words=150, random_state=config.SEED)
    wc.generate_from_frequencies(dict(zip(vocab, freq)))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plots.save(fig, "eda_wordcloud.png")
except ImportError:
    print("wordcloud no instalado: se omite la nube de palabras")

# Términos más característicos de cada área de nivel 1 (TF-IDF medio por clase)
tv = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
                     min_df=5, max_df=0.5, sublinear_tf=True)
T = tv.fit_transform(train["summary"])
tv_vocab = np.array(tv.get_feature_names_out())
rows = []
for area in plots.L1_ORDER:
    mask = (train["label_l1_name"] == area).to_numpy()
    in_cls = np.asarray(T[mask].mean(axis=0)).ravel()
    out_cls = np.asarray(T[~mask].mean(axis=0)).ravel()
    idx = np.argsort(in_cls - out_cls)[::-1][:12]
    rows.append({"area": area, "top_terms": ", ".join(tv_vocab[idx])})
pd.DataFrame(rows).to_csv(R / "eda_terms_by_l1.csv", index=False)

# -----------------------------------------------------------------------------
# 6. Ejemplos de resumen por área (train)
# -----------------------------------------------------------------------------
lines = ["# Ejemplos de resúmenes por área de nivel 1 (partición de entrenamiento)\n"]
rng = np.random.default_rng(config.SEED)
for area in plots.L1_ORDER:
    sub = train[(train["label_l1_name"] == area) & train["summary_words"].between(120, 200)]
    r = sub.iloc[rng.integers(len(sub))]
    lines.append(f"## {area} → {r.label_l2_name}\n\n**{r.title}** ({r.acronym}, {r.start_year})\n\n"
                 f"> {r.summary.strip()[:700]}{'…' if len(r.summary) > 700 else ''}\n")
(R / "eda_examples.md").write_text("\n".join(lines), encoding="utf-8")

# Un ejemplo de cada disciplina de nivel 2 (train). Se toma el proyecto de menor
# projectID con un resumen de longitud media, para que la elección sea determinista.
lines = ["# Un ejemplo de resumen por disciplina de nivel 2 (partición de entrenamiento)\n"]
for area in plots.L1_ORDER:
    in_area = train[train["label_l1_name"] == area]
    for name, sub in sorted(in_area.groupby("label_l2_name"), key=lambda g: g[0]):
        mid = sub[sub["summary_words"].between(120, 200)]
        r = (mid if len(mid) else sub).sort_values("projectID").iloc[0]
        lines.append(f"## {name} ({area})\n\n**{r.title}** (proyecto {r.projectID}, {r.start_year})\n\n"
                     f"> {r.summary.strip()[:500]}{'…' if len(r.summary) > 500 else ''}\n")
(R / "eda_examples_l2.md").write_text("\n".join(lines), encoding="utf-8")

with open(R / "eda_summary.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False, default=str)

print("\nFiguras en figures/ y tablas en results/.")

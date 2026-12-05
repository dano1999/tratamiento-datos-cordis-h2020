"""Carga de datos, construcción de la variable objetivo y partición train/val/test.

Cada término EuroSciVoc del proyecto se sube por la jerarquía hasta su
ancestro de nivel 2. Los términos de nivel 1 no tienen ninguno y se descartan.
La etiqueta es el nivel 2 del primer término válido, y la de nivel 1, su raíz.
Los proyectos sin ningún término válido quedan fuera.

También se guardan todas las categorías de nivel 2 y 1 de cada proyecto
(`all_l2`, `all_l1`). La clasificación de etiqueta única no las usa como
objetivo, pero sirven para el análisis de errores, y la extensión
multietiqueta entrena con `all_l2`.
"""
from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cordis import config

LabelRule = Literal["first_valid", "first_code"]


# ----------------------------------------------------------------------------
# Taxonomía EuroSciVoc
# ----------------------------------------------------------------------------
@dataclass
class Taxonomy:
    """Jerarquía EuroSciVoc: camino desde la raíz y nombre de cada código."""
    path: dict[int, tuple[int, ...]]  # código -> camino de ids desde la raíz
    name: dict[int, str]  # código -> nombre de la categoría

    def level2(self, code: int) -> int | None:
        """Ancestro de nivel 2 del código (o el propio código si es de nivel 2)."""
        p = self.path.get(code)
        return p[1] if p is not None and len(p) >= 2 else None

    def level1(self, code: int) -> int | None:
        """Raíz (nivel 1) del código, o None si no está en la taxonomía."""
        p = self.path.get(code)
        return p[0] if p is not None else None

    def level(self, code: int) -> int | None:
        """Profundidad del código en la jerarquía (1 = raíz), o None si no existe."""
        p = self.path.get(code)
        return len(p) if p is not None else None


def load_taxonomy(path: Path = config.SCIVOC_XLSX) -> Taxonomy:
    """Lee SciVocCodes.xlsx y construye la taxonomía."""
    s = pd.read_excel(path)
    # Algunas filas no tienen código (full_code acaba en '/') y ningún proyecto
    # puede referirse a ellas.
    s = s.dropna(subset=["code"]).copy()
    s["code"] = s["code"].astype(int)
    tpath = {
        r.code: tuple(int(x) for x in r.full_code.strip("/").split("/"))
        for r in s.itertuples()
    }
    tname = dict(zip(s["code"], s["title"]))
    return Taxonomy(path=tpath, name=tname)


# ----------------------------------------------------------------------------
# Proyectos
# ----------------------------------------------------------------------------
def _parse_list(x) -> list:
    """'[155, 56306972]' -> [155, 56306972], y NaN -> []."""
    if isinstance(x, str) and x.strip():
        return list(ast.literal_eval(x))
    return []


EXCEL_CELL_LIMIT = 32767
_ID_RE = re.compile(r"'([^']+)'")


def _count_ids(x) -> int:
    """Nº de IDs distintos en una celda tipo "['a', 'b', ...]" (tolera truncado)."""
    return len(set(_ID_RE.findall(x))) if isinstance(x, str) else 0


def load_raw_projects(path: Path = config.PROJECTS_XLSX) -> pd.DataFrame:
    """Lee projects.xlsx. Es un Excel grande y tarda en cargarse."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No encuentro {path}. Copia projects.xlsx y SciVocCodes.xlsx en "
            f"data/raw/ o define la variable de entorno CORDIS_DATA_DIR."
        )
    return pd.read_excel(path)


def add_labels(
    df: pd.DataFrame, tax: Taxonomy, rule: LabelRule = "first_valid"
) -> pd.DataFrame:
    """Añade las etiquetas de nivel 2 y 1 (código y nombre) y las listas all_l2 y all_l1.

    rule="first_valid": primer término con ancestro de nivel 2, como describe el
        enunciado.
    rule="first_code": solo se mira el primer término y, si es de nivel 1, el
        proyecto se descarta. Es la regla del punto de control del enunciado y
        pierde los pocos proyectos cuyo primer término es una raíz.
    """
    df = df.copy()
    codes = df["euroSciVocCode"].map(_parse_list)
    df["n_scivoc_codes"] = codes.map(len)

    def pick(lst: list[int]) -> int | None:
        if rule == "first_code":
            return tax.level2(lst[0]) if lst else None
        for c in lst:
            l2 = tax.level2(c)
            if l2 is not None:
                return l2
        return None

    def uniq(seq):
        return list(dict.fromkeys(x for x in seq if x is not None))

    df["label_l2"] = codes.map(pick).astype("Int64")
    df["label_l1"] = df["label_l2"].map(
        lambda c: tax.level1(int(c)) if pd.notna(c) else pd.NA
    ).astype("Int64")
    df["all_l2"] = codes.map(lambda l: uniq(tax.level2(c) for c in l))
    df["all_l1"] = codes.map(
        lambda l: uniq(tax.level1(c) for c in l if tax.level2(c) is not None)
    )
    df["label_l2_name"] = df["label_l2"].map(lambda c: tax.name.get(c) if pd.notna(c) else None)
    df["label_l1_name"] = df["label_l1"].map(lambda c: tax.name.get(c) if pd.notna(c) else None)
    return df



def majority_label_change(df: pd.DataFrame, tax: Taxonomy) -> tuple[float, float]:
    """Fracción de etiquetas de nivel 2 y 1 que cambiarían con la regla de la mayoría.

    Mide lo arbitrario de quedarse con una sola etiqueta: en vez del primer
    término válido se toma la categoría más repetida entre sus ancestros. Los
    empates los gana la que aparece antes, así que solo cuentan los cambios
    reales. `df` debe tener solo proyectos con etiqueta válida.
    """
    codes = df["euroSciVocCode"].map(_parse_list)
    l2 = codes.map(lambda lst: [tax.level2(c) for c in lst if tax.level2(c) is not None])
    l1 = l2.map(lambda lst: [tax.level1(c) for c in lst])

    def most_common(lst: list[int]) -> int:
        return Counter(lst).most_common(1)[0][0]

    change_l2 = (l2.map(most_common) != df["label_l2"].astype(int)).mean()
    change_l1 = (l1.map(most_common) != df["label_l1"].astype(int)).mean()
    return float(change_l2), float(change_l1)

def add_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Añade variables derivadas de los metadatos (año, duración, países, publicaciones, longitud del resumen)."""
    df = df.copy()
    df["start_year"] = df["startDate"].dt.year.astype("Int64")
    df["duration_days"] = (df["endDate"] - df["startDate"]).dt.days.astype("Int64")
    df["n_countries"] = df["countryContr"].fillna("").str.split().map(len)
    # Excel corta las celdas a 32.767 caracteres y algunas listas de publicaciones
    # llegan truncadas. Se cuentan los IDs con una regex y se marca el truncado,
    # porque en esas filas el número es solo un mínimo.
    df["n_publications"] = df["publicationID"].map(_count_ids)
    df["publications_truncated"] = df["publicationID"].fillna("").str.len().ge(EXCEL_CELL_LIMIT)
    df["n_patents"] = df["patentID"].map(_count_ids)
    df["summary_words"] = df["summary"].fillna("").str.split().map(len)
    return df


# ----------------------------------------------------------------------------
# Partición
# ----------------------------------------------------------------------------
def make_split(
    df: pd.DataFrame,
    label_col: str = "label_l2",
    val_size: float = config.VAL_SIZE,
    test_size: float = config.TEST_SIZE,
    seed: int = config.SEED,
) -> pd.Series:
    """Partición estratificada train/val/test, fija y reproducible.

    Hay resúmenes duplicados exactos con distinto ID. Para
    que un mismo texto no aparezca a la vez en train y en test, se parte sobre
    textos únicos y luego cada proyecto hereda la partición de su texto.
    """
    groups = df.groupby("summary", sort=False)[label_col].first()
    idx = np.arange(len(groups))
    y = groups.to_numpy()
    trval, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(
        trval, test_size=rel_val, stratify=y[trval], random_state=seed
    )
    part = np.empty(len(groups), dtype=object)
    part[train], part[val], part[test] = "train", "val", "test"
    mapping = dict(zip(groups.index, part))
    return df["summary"].map(mapping).rename("split")


# ----------------------------------------------------------------------------
# Punto de entrada principal
# ----------------------------------------------------------------------------
KEEP_COLS = [
    "projectID", "acronym", "title", "summary",
    "label_l2", "label_l2_name", "label_l1", "label_l1_name", "all_l2", "all_l1",
    "n_scivoc_codes", "startDate", "endDate", "start_year", "duration_days",
    "totalCost", "ecMaxContribution", "coordinatorCountry", "n_countries",
    "fundingScheme", "n_publications", "publications_truncated", "n_patents", "summary_words", "split",
]


def build_dataset(rule: LabelRule = "first_valid") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye el dataset de trabajo a partir de los Excel.

    Devuelve los proyectos con etiqueta válida y su partición, y todos los
    proyectos con sus etiquetas (para las cifras de control).
    """
    tax = load_taxonomy()
    raw = load_raw_projects()
    full = add_metadata(add_labels(raw, tax, rule=rule))
    ds = full[full["label_l2"].notna()].reset_index(drop=True)
    ds["split"] = make_split(ds)
    return ds[KEEP_COLS], full


def load_dataset() -> pd.DataFrame:
    """Carga el dataset ya procesado (ejecuta antes scripts/01_prepare_data.py)."""
    if not config.DATASET_PARQUET.exists():
        raise FileNotFoundError(
            "Falta data/processed/dataset.parquet: ejecuta scripts/01_prepare_data.py"
        )
    return pd.read_parquet(config.DATASET_PARQUET)


def get_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Filas de una partición ("train", "val" o "test"), con el índice reiniciado."""
    return df[df["split"] == name].reset_index(drop=True)

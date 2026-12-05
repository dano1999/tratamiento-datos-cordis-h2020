"""Rutas, partición y semilla comunes a todo el proyecto.

Las rutas parten de la raíz del repositorio. Si los Excel están en otra carpeta,
se indica con la variable de entorno CORDIS_DATA_DIR.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# config.py está en src/cordis, así que la raíz queda dos niveles más arriba
ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = Path(os.environ.get("CORDIS_DATA_DIR", ROOT / "data" / "raw"))
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

PROJECTS_XLSX = RAW_DIR / "projects.xlsx"
SCIVOC_XLSX = RAW_DIR / "SciVocCodes.xlsx"
DATASET_PARQUET = PROCESSED_DIR / "dataset.parquet"

SEED = 42

# Proporciones de train, validación y test
VAL_SIZE = 0.15
TEST_SIZE = 0.15


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas de random, numpy y torch (si está instalado).

    PYTHONHASHSEED solo afecta a los procesos que se lancen después, como los de joblib.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    """Crea las carpetas de salida si no existen."""
    for d in (PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

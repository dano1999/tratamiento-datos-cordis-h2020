"""Configuración global del proyecto: rutas, partición y semilla.

Las rutas se resuelven desde la raíz del repositorio, así que los scripts
funcionan igual desde cualquier carpeta. Si los Excel están en otro sitio,
basta con definir la variable de entorno CORDIS_DATA_DIR.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# Raíz del repositorio: src/cordis/config.py -> sube dos niveles
ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = Path(os.environ.get("CORDIS_DATA_DIR", ROOT / "data" / "raw"))
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

PROJECTS_XLSX = RAW_DIR / "projects.xlsx"
SCIVOC_XLSX = RAW_DIR / "SciVocCodes.xlsx"
DATASET_PARQUET = PROCESSED_DIR / "dataset.parquet"

SEED = 42

# Proporciones de la partición (train / val / test)
VAL_SIZE = 0.15
TEST_SIZE = 0.15


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas de random, numpy y (si está instalado) torch.

    PYTHONHASHSEED solo afecta a los procesos que se lancen después, como los
    trabajadores de joblib. El hash del proceso actual ya está fijado.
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

"""Estilo común de las figuras (PNG estáticos que se enlazan en el README)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from cordis import config

# Paleta categórica de orden fijo (no se recicla).
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = "#257de0"  # magnitudes de una sola serie
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# Las 6 áreas de nivel 1, siempre con el mismo color en todas las figuras.
L1_ORDER = [
    "natural sciences", "engineering and technology", "social sciences",
    "medical and health sciences", "humanities", "agricultural sciences",
]
L1_COLORS = dict(zip(L1_ORDER, CATEGORICAL))


def setup() -> None:
    """Aplica el estilo común a matplotlib."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "text.color": TEXT, "legend.frameon": False,
    })


def save(fig, name: str) -> Path:
    """Guarda la figura en figures/ con el nombre dado, la cierra y devuelve la ruta."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path

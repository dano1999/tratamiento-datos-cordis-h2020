"""Comprueba que el entorno está bien montado: librerías, modelo de spaCy, GPU y datos.

Uso:  python scripts/00_check_env.py
"""
import importlib
import sys

from cordis import config

PKGS = ["numpy", "pandas", "openpyxl", "pyarrow", "sklearn", "scipy", "matplotlib",
        "seaborn", "wordcloud", "spacy", "gensim", "torch", "transformers", "tqdm"]

print(f"Python {sys.version.split()[0]}  ({sys.executable})")
ok = True
for name in PKGS:
    try:
        m = importlib.import_module(name)
        print(f"  [OK] {name:13s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  [!!] {name:13s} -> {e}")

try:
    import spacy
    spacy.load("en_core_web_sm")
    print("  [OK] spaCy en_core_web_sm")
except Exception:  # noqa: BLE001
    ok = False
    print("  [!!] Falta el modelo de spaCy: python -m spacy download en_core_web_sm")

try:
    import torch
    print(f"  GPU CUDA disponible: {torch.cuda.is_available()}")
except ImportError:
    pass

for f in (config.PROJECTS_XLSX, config.SCIVOC_XLSX):
    print(f"  [{'OK' if f.exists() else '!!'}] {f}")
    ok &= f.exists()

print("\nTodo listo." if ok else "\nHay cosas que arreglar (mira las líneas con [!!]).")

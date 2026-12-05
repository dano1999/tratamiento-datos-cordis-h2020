"""Embeddings de un Transformer congelado, usado solo para extraer características.

Cada resumen es la media de los vectores de sus tokens (mean pooling). Los que pasan
de 512 tokens se trocean para no perder texto.
"""
from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def pick_device() -> torch.device:
    """Devuelve la GPU si hay una disponible y, si no, la CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def token_lengths(texts: Sequence[str], tokenizer) -> np.ndarray:
    """Número de tokens de cada texto, sin contar los especiales."""
    ids = tokenizer(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
    return np.array([len(x) for x in ids])


def _make_chunks(ids: list[list[int]], window: int) -> list[tuple[int, list[int]]]:
    """Parte cada documento en trozos de como mucho `window` tokens."""
    chunks = []
    for doc, seq in enumerate(ids):
        if not seq:
            chunks.append((doc, []))
            continue
        for start in range(0, len(seq), window):
            chunks.append((doc, seq[start:start + window]))
    return chunks


@torch.inference_mode()
def embed_documents(texts: Sequence[str], tokenizer, model, batch_size: int = 32,
                    max_length: int = 512, device: torch.device | None = None,
                    fp16: bool = True) -> tuple[np.ndarray, dict]:
    """Calcula un vector por documento con el modelo congelado.

    Los trozos se agrupan por longitud para rellenar lo mínimo y en GPU se usa fp16.
    El resultado vuelve en el orden original.
    """
    device = device or pick_device()
    model.to(device).eval()
    use_amp = fp16 and device.type == "cuda"

    ids = tokenizer(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
    window = max_length - 2  # se reservan dos posiciones para <s> y </s>
    chunks = _make_chunks(ids, window)
    order = np.argsort([len(c[1]) for c in chunks])

    hidden = model.config.hidden_size
    sums = np.zeros((len(texts), hidden), dtype=np.float64)
    counts = np.zeros(len(texts), dtype=np.int64)
    cls_id, sep_id, pad_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id

    t0 = time.time()
    for b in range(0, len(order), batch_size):
        batch = [chunks[i] for i in order[b:b + batch_size]]
        width = max(len(seq) for _, seq in batch) + 2
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        content = torch.zeros((len(batch), width), dtype=torch.bool)  # tokens del texto
        for row, (_, seq) in enumerate(batch):
            full = [cls_id, *seq, sep_id]
            input_ids[row, :len(full)] = torch.tensor(full)
            attention[row, :len(full)] = 1
            content[row, 1:len(seq) + 1] = True
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids.to(device), attention_mask=attention.to(device))
        states = out.last_hidden_state.float()
        mask = content.to(device).unsqueeze(-1)
        chunk_sums = (states * mask).sum(dim=1).cpu().numpy()
        chunk_counts = content.sum(dim=1).numpy()
        for row, (doc, _) in enumerate(batch):
            sums[doc] += chunk_sums[row]
            counts[doc] += chunk_counts[row]

    vecs = np.zeros_like(sums, dtype=np.float32)
    nonzero = counts > 0
    vecs[nonzero] = (sums[nonzero] / counts[nonzero, None]).astype(np.float32)
    n_long = int(sum(len(s) > window for s in ids))
    info = {
        "n_docs": len(texts),
        "n_chunks": len(chunks),
        "docs_over_limit": n_long,
        "pct_docs_over_limit": round(100 * n_long / len(texts), 2),
        "docs_without_tokens": int((~nonzero).sum()),
        "seconds": round(time.time() - t0, 1),
        "device": str(device),
        "fp16": use_amp,
    }
    return vecs, info


def load_frozen(model_name: str):
    """Carga el tokenizador y el modelo (la primera vez se descargan)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    for p in model.parameters():
        p.requires_grad_(False)
    return tokenizer, model

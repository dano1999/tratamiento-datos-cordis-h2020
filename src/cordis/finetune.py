"""Fine-tuning de un Transformer preentrenado para la clasificación de nivel 2.

A diferencia de los embeddings congelados, aquí se actualizan todos los pesos
del Transformer con las etiquetas del problema: el modelo aprende qué rasgos
del texto distinguen las disciplinas, en lugar de reutilizar una
representación genérica.

El bucle de entrenamiento está escrito directamente en PyTorch para que cada
paso sea explícito: pérdida de entropía cruzada ponderada por clase,
optimizador AdamW, tasa de aprendizaje con calentamiento lineal y decaimiento
lineal, precisión mixta en GPU y selección de la mejor época por macro-F1 en
validación.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from cordis import config
from cordis.models import scores
from cordis.nn import class_weights


@dataclass
class FinetuneConfig:
    """Hiperparámetros del fine-tuning (valores habituales para modelos base)."""

    model_name: str = "roberta-base"
    max_length: int = 512
    batch_size: int = 8
    grad_accum: int = 4          # lote efectivo = batch_size · grad_accum = 32
    lr: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 4
    warmup_ratio: float = 0.06
    class_weighted: bool = True
    seed: int = config.SEED


@dataclass
class FinetuneResult:
    """Pesos de la mejor época y la historia del entrenamiento."""

    best_epoch: int
    best_val: dict
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def encode(texts: list[str], tokenizer, max_length: int) -> list[list[int]]:
    """Tokeniza los resúmenes una sola vez, truncando a la longitud máxima del modelo.

    Con roberta-base solo 26 resúmenes (0,08 %) superan los 512 tokens, así que
    truncar pierde una fracción despreciable del texto.
    """
    return tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]


def make_loader(ids: list[list[int]], labels: np.ndarray | None, pad_id: int,
                batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    """Lotes con relleno dinámico: cada lote se rellena solo hasta su secuencia más larga."""

    def collate(batch):
        width = max(len(x[0]) for x in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for i, (seq, _) in enumerate(batch):
            input_ids[i, :len(seq)] = torch.tensor(seq)
            attention[i, :len(seq)] = 1
        y = torch.tensor([x[1] for x in batch], dtype=torch.long)
        return input_ids, attention, y

    items = list(zip(ids, labels if labels is not None else [-1] * len(ids)))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=gen)


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    """bf16 si la GPU lo soporta (más estable que fp16), fp16 si no, nada en CPU."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.inference_mode()
def predict_proba(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Probabilidades de cada clase para todos los documentos del cargador."""
    model.eval()
    dtype = _amp_dtype(device)
    out = []
    for input_ids, attention, _ in loader:
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def finetune(model, train_loader: DataLoader, val_loader: DataLoader, y_train: np.ndarray,
             y_val: np.ndarray, n_classes: int, cfg: FinetuneConfig,
             device: torch.device, log=print) -> FinetuneResult:
    """Ajusta el modelo y lo deja con los pesos de la época de mejor macro-F1 en validación."""
    torch.manual_seed(cfg.seed)
    model.to(device)
    weights = class_weights(y_train, n_classes).to(device) if cfg.class_weighted else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    total_steps = cfg.epochs * int(np.ceil(len(train_loader) / cfg.grad_accum))
    warmup = max(1, int(cfg.warmup_ratio * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    dtype = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    best_f1, best_state, best_epoch, best_val, history = -1.0, None, 0, {}, []
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, n = 0.0, 0
        opt.zero_grad()
        for step, (input_ids, attention, y) in enumerate(train_loader, start=1):
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits
            loss = loss_fn(logits.float(), y.to(device))
            scaler.scale(loss / cfg.grad_accum).backward()
            running += loss.item() * len(y)
            n += len(y)
            if step % cfg.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
            if step % 500 == 0:
                log(f"  época {epoch} · lote {step}/{len(train_loader)} · pérdida media {running / n:.4f}")
        val = scores(y_val, predict_proba(model, val_loader, device).argmax(1))
        history.append({"epoch": epoch, "train_loss": running / n,
                        **{f"val_{k}": v for k, v in val.items()},
                        "elapsed_min": round((time.time() - t0) / 60, 1)})
        log(f"Época {epoch}: pérdida {running / n:.4f} · val macro-F1 {val['macro_f1']:.4f} · "
            f"val accuracy {val['accuracy']:.4f} · {(time.time() - t0) / 60:.1f} min")
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, best_val = val["macro_f1"], epoch, val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return FinetuneResult(best_epoch, best_val, history, round(time.time() - t0, 1))

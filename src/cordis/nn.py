"""Perceptrón multicapa en PyTorch sobre las mismas entradas que scikit-learn.

Una o dos capas ocultas con dropout y parada temprana por macro-F1 de validación.
Al final se recuperan los pesos de la mejor época.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import sparse
from torch import nn

from cordis import config
from cordis.models import scores


class MLP(nn.Module):
    """Capas ocultas Linear, ReLU y Dropout, y una capa lineal de salida."""

    def __init__(self, in_dim: int, n_classes: int, hidden: tuple[int, ...] = (512,),
                 dropout: float = 0.3):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pasa el lote por la red sin densificar las entradas dispersas.

        Con TF-IDF cada documento tiene muy pocos términos, así que el producto disperso
        es mucho más rápido.
        """
        if x.is_sparse:
            first = self.net[0]
            x = torch.sparse.mm(x, first.weight.t()) + first.bias
            return self.net[1:](x)
        return self.net(x)


@dataclass
class TrainConfig:
    """Hiperparámetros de entrenamiento de la red."""

    hidden: tuple[int, ...] = (512,)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 5
    class_weighted: bool = True
    seed: int = config.SEED


@dataclass
class TrainResult:
    """Modelo con los pesos de la mejor época y el historial de entrenamiento."""

    model: MLP
    best_epoch: int
    best_val: dict
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """Pesos inversos a la frecuencia de cada clase en train.

    Es la fórmula de `class_weight="balanced"` de scikit-learn,
    n_muestras / (n_clases · n_muestras_de_la_clase).
    """
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = len(y) / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def _to_tensor(x, device: torch.device) -> torch.Tensor:
    """Pasa un lote de scipy o numpy a tensor de PyTorch en el dispositivo.

    Las matrices dispersas siguen siendo dispersas (COO).
    """
    if sparse.issparse(x):
        x = x.tocsr(copy=True)
        x.sum_duplicates()  # ordena los índices de cada fila y elimina duplicados
        coo = x.tocoo()
        idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        val = torch.from_numpy(coo.data.astype(np.float32))
        # Tras sum_duplicates ya es coalescente, no hace falta que PyTorch lo compruebe
        return torch.sparse_coo_tensor(idx, val, coo.shape, check_invariants=False,
                                       is_coalesced=True).to(device)
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)


@torch.inference_mode()
def predict_proba(model: MLP, x, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    """Probabilidades de cada clase para todas las filas de `x`."""
    model.eval()
    out = []
    for start in range(0, x.shape[0], batch_size):
        logits = model(_to_tensor(x[start:start + batch_size], device))
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out)


def train_mlp(x_train, y_train: np.ndarray, x_val, y_val: np.ndarray, n_classes: int,
              cfg: TrainConfig, device: torch.device) -> TrainResult:
    """Entrena la red con parada temprana sobre la macro-F1 de validación.

    Las etiquetas van de 0 a n_classes-1. Los lotes se barajan con semilla para poder
    repetir el entrenamiento.
    """
    torch.manual_seed(cfg.seed)
    gen = np.random.default_rng(cfg.seed)
    model = MLP(x_train.shape[1], n_classes, cfg.hidden, cfg.dropout).to(device)
    weights = class_weights(y_train, n_classes).to(device) if cfg.class_weighted else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y_train_t = torch.from_numpy(y_train.astype(np.int64))

    best_f1, best_state, best_epoch, best_val, waited = -1.0, None, 0, {}, 0
    history = []
    t0 = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = gen.permutation(x_train.shape[0])
        total, n = 0.0, 0
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            xb = _to_tensor(x_train[idx], device)
            yb = y_train_t[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        val = scores(y_val, predict_proba(model, x_val, device).argmax(1))
        history.append({"epoch": epoch, "train_loss": total / n, **{f"val_{k}": v for k, v in val.items()}})
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, best_val, waited = val["macro_f1"], epoch, val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return TrainResult(model, best_epoch, best_val, history, round(time.time() - t0, 1))

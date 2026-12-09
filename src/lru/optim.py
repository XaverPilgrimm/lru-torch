"""Optimizer parameter groups as in the paper:

- λ (ν, θ), B and γ: learning rate × ssm_lr_factor, no weight decay
- matrices (Linear, Embedding, C): weight decay
- vectors (biases, norms, D): no weight decay
"""

import torch.nn as nn

from lru.layer import LRU, SSM_PARAM_NAMES


def param_groups(
    model: nn.Module, lr: float, weight_decay: float = 0.05, ssm_lr_factor: float = 1.0
) -> list[dict]:
    """Example:  torch.optim.AdamW(param_groups(model, lr=1e-3, ssm_lr_factor=0.25))"""
    ssm_ids = {
        id(getattr(m, name)) for m in model.modules() if isinstance(m, LRU) for name in SSM_PARAM_NAMES
    }
    ssm, decay, no_decay = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in ssm_ids:
            ssm.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)

    groups = [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": ssm, "lr": lr * ssm_lr_factor, "weight_decay": 0.0},
    ]
    return [g for g in groups if g["params"]]

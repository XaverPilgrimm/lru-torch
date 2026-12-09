"""Residual block as in the paper:  x + Mixer(LRU(Norm(x)))  (pre-norm).

The mixer is a GLU with dropout. The "glu_simple" variant drops the extra
linear layer (used for PathX in the paper).
"""

import torch
import torch.nn as nn

from lru.layer import LRU


class MaskedBatchNorm1d(nn.Module):
    """BatchNorm over (batch, time) for (B, T, C) inputs that ignores padding."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.training:
            if mask is None:
                mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            m = mask.unsqueeze(-1).to(x.dtype)
            n = m.sum().clamp_min(1)
            mean = (x * m).sum(dim=(0, 1)) / n
            var = (((x - mean) ** 2) * m).sum(dim=(0, 1)) / n
            with torch.no_grad():
                unbiased = var * n / (n - 1).clamp_min(1)
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(unbiased, self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class _LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return super().forward(x)


class LRUBlock(nn.Module):
    """
    Args:
        d_model, d_state: see LRU
        dropout:          dropout in the mixer
        norm:             "batch" (paper, masked) or "layer"
        mixer:            "glu" (Linear -> GLU -> Linear) or "glu_simple" (Linear -> GLU)
        **lru_kwargs:     r_min, r_max, max_phase, bidirectional
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        dropout: float = 0.0,
        norm: str = "batch",
        mixer: str = "glu",
        **lru_kwargs,
    ) -> None:
        super().__init__()
        if norm == "batch":
            self.norm = MaskedBatchNorm1d(d_model)
        elif norm == "layer":
            self.norm = _LayerNorm(d_model)
        else:
            raise ValueError(f"unknown norm: {norm}")

        self.lru = LRU(d_model, d_state, **lru_kwargs)

        layers: list[nn.Module] = [nn.Linear(d_model, 2 * d_model), nn.GLU(dim=-1)]
        if mixer == "glu":
            layers.append(nn.Linear(d_model, d_model))
        elif mixer != "glu_simple":
            raise ValueError(f"unknown mixer: {mixer}")
        layers.append(nn.Dropout(dropout))
        self.mixer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.mixer(self.lru(self.norm(x, mask), mask))
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x

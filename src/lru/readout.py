"""Pool a sequence (B, T, H) into a vector (B, H)."""

import torch

READOUTS = ("mean", "max", "last", "first", "none")


def readout(x: torch.Tensor, mode: str = "mean", mask: torch.Tensor | None = None) -> torch.Tensor:
    """
    mode:
        "mean"  mean over valid positions
        "max"   max over valid positions
        "last"  last valid position
        "first" first position
        "none"  no pooling, returns (B, T, H)
    """
    if mode == "none":
        return x
    if mode == "first":
        return x[:, 0]
    if mode == "mean":
        if mask is None:
            return x.mean(dim=1)
        m = mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
    if mode == "max":
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return x.amax(dim=1)
    if mode == "last":
        if mask is None:
            return x[:, -1]
        idx = (mask.long().sum(dim=1) - 1).clamp_min(0)
        return x[torch.arange(x.shape[0], device=x.device), idx]
    raise ValueError(f"unknown readout: {mode} (allowed: {READOUTS})")

"""Full model: encoder -> n_layers x LRUBlock -> readout -> head."""

import math

import torch
import torch.nn as nn

from lru.block import LRUBlock
from lru.readout import readout


class LRUModel(nn.Module):
    """
    Args:
        d_input:    features per time step (float inputs), e.g. 3 for xyz
        d_model:    width H
        d_state:    state size N
        n_layers:   number of blocks
        d_output:   output size of the head (e.g. number of classes).
                    None = no head, the model returns features.
        vocab_size: if set, the model expects token ids and uses an embedding
                    instead of the linear input projection
        readout:    "mean", "max", "last", "first" or "none" (per-step output)
        dropout, norm, mixer, bidirectional, r_min, r_max, max_phase: see LRUBlock / LRU

    Input:   x (B, T, d_input) float or (B, T) token ids, optional mask (B, T) bool
    Output:  (B, d_output), or (B, T, d_output) for readout="none"
    """

    def __init__(
        self,
        d_input: int,
        d_model: int,
        d_state: int,
        n_layers: int,
        d_output: int | None = None,
        vocab_size: int | None = None,
        readout: str = "mean",
        dropout: float = 0.0,
        norm: str = "batch",
        mixer: str = "glu",
        bidirectional: bool = False,
        r_min: float = 0.0,
        r_max: float = 1.0,
        max_phase: float = 2 * math.pi,
    ) -> None:
        super().__init__()
        self.readout_mode = readout
        self.encoder = nn.Embedding(vocab_size, d_model) if vocab_size else nn.Linear(d_input, d_model)
        self.blocks = nn.ModuleList(
            LRUBlock(
                d_model, d_state, dropout=dropout, norm=norm, mixer=mixer,
                bidirectional=bidirectional, r_min=r_min, r_max=r_max, max_phase=max_phase,
            )
            for _ in range(n_layers)
        )
        self.head = nn.Linear(d_model, d_output) if d_output is not None else nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.encoder(x)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(readout(x, self.readout_mode, mask))

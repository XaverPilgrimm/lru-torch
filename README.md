# lru-torch

[![tests](https://github.com/XaverPilgrimm/lru-torch/actions/workflows/tests.yml/badge.svg)](https://github.com/XaverPilgrimm/lru-torch/actions/workflows/tests.yml)

A small, dependency-free PyTorch implementation of the **Linear Recurrent Unit**
(Orvieto et al., 2023, [*Resurrecting Recurrent Neural Networks for Long Sequences*](https://arxiv.org/abs/2303.06349)).

- LRU layer with parallel scan, uni- and bidirectional
- Padding-aware: with a `mask`, outputs at valid positions are exactly the same as without padding (both directions, incl. masked BatchNorm)
- Residual block and full model as described in the paper
- Optimizer parameter groups as in the paper (reduced LR, no weight decay for λ, B, γ)
- Tested against a step-by-step reference implementation of the paper equations

## Install

```bash
uv add git+https://github.com/XaverPilgrimm/lru-torch
# or
pip install git+https://github.com/XaverPilgrimm/lru-torch
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.1. No other dependencies.

## Usage

```python
import torch
from lru import LRUModel, param_groups

model = LRUModel(
    d_input=3,          # features per time step
    d_model=128,
    d_state=256,
    n_layers=6,
    d_output=10,        # classes; None returns features
    readout="mean",     # "mean" | "max" | "last" | "first" | "none"
    bidirectional=False,
    r_min=0.9, r_max=0.999,
)

x = torch.randn(8, 1024, 3)                     # (B, T, d_input)
mask = torch.ones(8, 1024, dtype=torch.bool)    # optional, True = valid
logits = model(x, mask)                         # (8, 10)

opt = torch.optim.AdamW(param_groups(model, lr=1e-3, weight_decay=0.05, ssm_lr_factor=0.25))
```

Token inputs: pass `vocab_size=...` and give `x` as `(B, T)` integer ids.

Only the layer:

```python
from lru import LRU
layer = LRU(d_model=128, d_state=256, r_min=0.9, r_max=0.999, bidirectional=True)
y = layer(x, mask)   # (B, T, 128) -> (B, T, 128)
```

## Example: adding problem

A classic long-range memory task: sum the two marked values in a long random sequence.
Baseline (no memory) is MSE ≈ 0.167; the LRU solves it on a CPU in about a minute:

```bash
python examples/adding_problem.py --seq-len 200 --steps 400
# ...
# test mse: 0.0026
```

## Design notes

| Topic | Choice |
|---|---|
| Recurrence | `h_t = λ ⊙ h_{t-1} + γ ⊙ B u_t`, `y_t = Re(C h_t) + D ⊙ u_t`, λ on a ring, γ = √(1−\|λ\|²) |
| Scan | `torch` associative scan (private API) if available, otherwise a pure-PyTorch Hillis–Steele scan. λ is never expanded to `(B, T, N)` in memory. Switch with `lru.scan.set_backend("native")`. |
| Precision | Complex math always runs in complex64, also under autocast. |
| Bidirectional | Per layer, as in S5: a second recurrence with its own λ, B, C, γ runs backwards; outputs are summed. |
| Block | Pre-norm: `x + Dropout(GLU(LRU(Norm(x))))`. `mixer="glu_simple"` drops the extra linear layer (paper: PathX). |
| Norm | Masked BatchNorm (paper) or LayerNorm (`norm="layer"`). |
| Padding | Padded inputs are zeroed before the recurrence and after every block, so padding cannot leak into valid positions. |

Paper hyperparameters for the LRA tasks (r_min/r_max, max_phase, LR factor, depth, …) are in Tables 8 and 9 of the paper.

## Tests

```bash
uv run pytest
```

Covers: parallel scan vs. sequential loop (values and gradients, both backends), layer vs. direct
implementation of the paper equations, causality, ring initialisation, padding invariance (layer and
full model, uni- and bidirectional, train and eval mode), autocast, optimizer groups, and a small
overfitting sanity check.

## Citation

Please cite the original paper. GitHub's "Cite this repository" button (from `CITATION.cff`) also offers a citation for this implementation.

```bibtex
@inproceedings{orvieto2023resurrecting,
  title     = {Resurrecting Recurrent Neural Networks for Long Sequences},
  author    = {Orvieto, Antonio and Smith, Samuel L. and Gu, Albert and Fernando, Anushan and
               Gulcehre, Caglar and Pascanu, Razvan and De, Soham},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2023}
}
```

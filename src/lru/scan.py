"""Scan for the diagonal linear recurrence  h_t = λ ⊙ h_{t-1} + b_t  (h_{-1} = 0).

Two implementations:

- "torch":  torch.associative_scan (private API from torch._higher_order_ops).
            Fastest. λ is only broadcast via expand(), never materialised per step.
- "native": Hillis-Steele scan in plain PyTorch, works everywhere. Because λ is
            constant over time, the step with offset d only needs the factor λ^d.

Default is "torch" if available, otherwise "native". Switch with
lru.scan.set_backend("native").
"""

import torch

try:
    from torch._higher_order_ops.associative_scan import associative_scan as _torch_associative_scan
except ImportError:  # older or changed PyTorch versions
    _torch_associative_scan = None

def _combine_for_check(e_i, e_j):
    return e_j[0] * e_i[0], e_j[0] * e_i[1] + e_j[1]


def _torch_scan_works() -> bool:
    """Older PyTorch versions ship associative_scan with a different API; check once."""
    if _torch_associative_scan is None:
        return False
    try:
        a = torch.full((1, 4, 1), 0.5 + 0j)
        b = torch.ones(1, 4, 1, dtype=torch.complex64)
        h = _torch_associative_scan(_combine_for_check, (a, b), dim=1, combine_mode="generic")[1]
        return bool(torch.allclose(h[0, :, 0].real, torch.tensor([1.0, 1.5, 1.75, 1.875])))
    except Exception:
        return False


_BACKEND = "torch" if _torch_scan_works() else "native"


def set_backend(name: str) -> None:
    global _BACKEND
    if name not in ("torch", "native"):
        raise ValueError("backend must be 'torch' or 'native'")
    if name == "torch" and _torch_associative_scan is None:
        raise RuntimeError("torch associative_scan is not available in this PyTorch version")
    _BACKEND = name


def get_backend() -> str:
    return _BACKEND


def _combine(e_i, e_j):
    a_i, b_i = e_i
    a_j, b_j = e_j
    return a_j * a_i, a_j * b_i + b_j


def _torch_scan(log_lambda: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lam = torch.exp(log_lambda).expand_as(b)
    return _torch_associative_scan(_combine, (lam, b), dim=1, combine_mode="generic")[1]


def _native_scan(log_lambda: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    T = b.shape[1]
    h, d = b, 1
    while d < T:
        # after this step: h_t = Σ_{j < 2d} λ^j · b_{t-j}
        shifted = torch.cat([h.new_zeros(h.shape[0], d, h.shape[2]), h[:, :-d]], dim=1)
        h = h + torch.exp(d * log_lambda) * shifted
        d *= 2
    return h


def parallel_scan(
    log_lambda: torch.Tensor, b: torch.Tensor, reverse: bool = False, backend: str | None = None
) -> torch.Tensor:
    """Parallel scan along the time axis (dim=1).

    Args:
        log_lambda: (N,) complex, log(λ) = -exp(ν_log) + i·exp(θ_log)
        b:          (B, T, N) complex, inputs B·u_t
        reverse:    scan from the end to the start (backward direction)
        backend:    "torch", "native" or None (= global setting)

    Returns:
        h: (B, T, N) complex, all hidden states
    """
    backend = backend or _BACKEND
    if reverse:
        b = b.flip(1)
    h = _torch_scan(log_lambda, b) if backend == "torch" else _native_scan(log_lambda, b)
    return h.flip(1) if reverse else h


def sequential_scan(log_lambda: torch.Tensor, b: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Reference implementation as a Python loop. Slow, for tests only."""
    if reverse:
        b = b.flip(1)
    lam = torch.exp(log_lambda)
    h = torch.zeros_like(b[:, 0])
    out = []
    for t in range(b.shape[1]):
        h = lam * h + b[:, t]
        out.append(h)
    h = torch.stack(out, dim=1)
    return h.flip(1) if reverse else h

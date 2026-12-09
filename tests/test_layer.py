import math

import pytest
import torch

from lru import LRU
from lru.scan import get_backend, parallel_scan, sequential_scan

ATOL = 1e-4


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def random_log_lambda(n):
    r = torch.empty(n).uniform_(0.5, 0.999)
    phase = torch.empty(n).uniform_(0, 2 * math.pi)
    return torch.complex(torch.log(r), phase)


BACKENDS = ["native"] + (["torch"] if get_backend() == "torch" else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("T", [1, 2, 3, 7, 64, 333])
@pytest.mark.parametrize("reverse", [False, True])
def test_parallel_scan_matches_sequential(backend, T, reverse):
    log_lam = random_log_lambda(16)
    b = torch.randn(2, T, 16, dtype=torch.complex64)
    torch.testing.assert_close(
        parallel_scan(log_lam, b, reverse, backend=backend),
        sequential_scan(log_lam, b, reverse),
        atol=ATOL,
        rtol=ATOL,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_scan_gradients_match_between_backends(backend):
    log_lam = random_log_lambda(8).requires_grad_()
    b = torch.randn(2, 100, 8, dtype=torch.complex64, requires_grad=True)
    parallel_scan(log_lam, b, backend=backend).abs().sum().backward()
    g_ref = [log_lam.grad.clone(), b.grad.clone()]
    log_lam.grad, b.grad = None, None
    sequential_scan(log_lam, b).abs().sum().backward()
    torch.testing.assert_close(log_lam.grad, g_ref[0], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(b.grad, g_ref[1], atol=1e-3, rtol=1e-3)


def reference_lru(lru: LRU, u: torch.Tensor) -> torch.Tensor:
    """Direct loop implementation of the paper equations."""
    y = lru.D * u
    for k in range(lru.nu_log.shape[0]):
        lam = torch.exp(torch.complex(-torch.exp(lru.nu_log[k]), torch.exp(lru.theta_log[k])))
        B = torch.complex(lru.B_re[k], lru.B_im[k]) * torch.exp(lru.gamma_log[k]).unsqueeze(-1)
        C = torch.complex(lru.C_re[k], lru.C_im[k])
        steps = range(u.shape[1]) if k == 0 else reversed(range(u.shape[1]))
        h = torch.zeros(u.shape[0], lru.d_state, dtype=torch.complex64)
        out = [None] * u.shape[1]
        for t in steps:
            h = lam * h + u[:, t].to(torch.complex64) @ B.T
            out[t] = (h @ C.T).real
        y = y + torch.stack(out, dim=1)
    return y


@pytest.mark.parametrize("bidirectional", [False, True])
def test_layer_matches_reference(bidirectional):
    lru = LRU(8, 16, r_min=0.9, r_max=0.999, bidirectional=bidirectional)
    u = torch.randn(3, 50, 8)
    with torch.no_grad():
        torch.testing.assert_close(lru(u), reference_lru(lru, u), atol=ATOL, rtol=ATOL)


def test_unidirectional_is_causal():
    lru = LRU(8, 16)
    u = torch.randn(2, 40, 8)
    u2 = u.clone()
    u2[:, 20:] += 3.0
    with torch.no_grad():
        torch.testing.assert_close(lru(u)[:, :20], lru(u2)[:, :20])


def test_bidirectional_sees_the_future():
    lru = LRU(8, 16, bidirectional=True)
    u = torch.randn(2, 40, 8)
    u2 = u.clone()
    u2[:, 20:] += 3.0
    with torch.no_grad():
        assert not torch.allclose(lru(u)[:, :20], lru(u2)[:, :20])


@pytest.mark.parametrize("r_min,r_max,max_phase", [(0.0, 1.0, 2 * math.pi), (0.9, 0.999, 2 * math.pi), (0.999, 0.9999, math.pi / 10)])
def test_initialization_on_ring(r_min, r_max, max_phase):
    lru = LRU(16, 512, r_min=r_min, r_max=r_max, max_phase=max_phase)
    lam = torch.exp(lru.log_lambda().detach())
    assert torch.isfinite(lam).all()
    assert (lam.abs() >= r_min - 1e-4).all() and (lam.abs() <= r_max + 1e-6).all()
    assert (lam.angle().remainder(2 * math.pi) <= max_phase + 1e-5).all()
    gamma = torch.exp(lru.gamma_log.detach())
    torch.testing.assert_close(gamma, torch.sqrt(1 - lam.abs() ** 2), atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_padding_does_not_change_valid_outputs(bidirectional):
    lru = LRU(8, 16, bidirectional=bidirectional)
    u = torch.randn(1, 30, 8)
    padded = torch.cat([u, torch.randn(1, 10, 8)], dim=1)  # garbage in the padding
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[:, :30] = True
    with torch.no_grad():
        torch.testing.assert_close(lru(padded, mask)[:, :30], lru(u), atol=ATOL, rtol=ATOL)


def test_gradients_are_finite():
    lru = LRU(8, 16, r_min=0.999, r_max=0.9999, bidirectional=True)
    lru(torch.randn(2, 256, 8)).pow(2).mean().backward()
    for name, p in lru.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_autocast_keeps_dtype_and_is_finite():
    lru = LRU(8, 16)
    u = torch.randn(2, 32, 8, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = lru(u)
    assert y.dtype == torch.bfloat16 and torch.isfinite(y.float()).all()

"""Linear Recurrent Unit (Orvieto et al., 2023, "Resurrecting Recurrent Neural
Networks for Long Sequences").

    h_t = λ ⊙ h_{t-1} + γ ⊙ (B u_t)
    y_t = Re(C h_t) + D ⊙ u_t

with λ = exp(-exp(ν_log) + i·exp(θ_log)), initialised uniformly on the ring
r_min ≤ |λ| ≤ r_max with phase in [0, max_phase], and the (trainable)
normalisation γ = sqrt(1 - |λ|²).

Bidirectional mode (as in S5): a second recurrence with its own parameters runs
backwards in time; both outputs are summed. D is shared.
"""

import math

import torch
import torch.nn as nn

from lru.scan import parallel_scan

# Parameters that get a reduced learning rate and no weight decay in the paper
SSM_PARAM_NAMES = ("nu_log", "theta_log", "gamma_log", "B_re", "B_im")


def _init_direction(d_state: int, d_model: int, r_min: float, r_max: float, max_phase: float):
    # |λ|² uniform in [r_min², r_max²]  ->  λ uniform on the ring
    u1, u2 = torch.rand(d_state), torch.rand(d_state)
    r_sq = (u1 * (r_max**2 - r_min**2) + r_min**2).clamp(1e-12, 1 - 1e-7)
    nu_log = torch.log(-0.5 * torch.log(r_sq))
    theta_log = torch.log((max_phase * u2).clamp_min(1e-8))
    gamma_log = 0.5 * torch.log1p(-r_sq)  # log sqrt(1 - |λ|²)

    B_re = torch.randn(d_state, d_model) / math.sqrt(2 * d_model)
    B_im = torch.randn(d_state, d_model) / math.sqrt(2 * d_model)
    C_re = torch.randn(d_model, d_state) / math.sqrt(d_state)
    C_im = torch.randn(d_model, d_state) / math.sqrt(d_state)
    return nu_log, theta_log, gamma_log, B_re, B_im, C_re, C_im


class LRU(nn.Module):
    """LRU layer. Input and output: (B, T, d_model).

    Args:
        d_model:       width H of input/output
        d_state:       (complex) state size N
        r_min, r_max:  ring for the initialisation of |λ|
        max_phase:     maximum phase of λ (paper: 2π, π/10 for PathX)
        bidirectional: add a backward recurrence
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        r_min: float = 0.0,
        r_max: float = 1.0,
        max_phase: float = 2 * math.pi,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        assert 0.0 <= r_min < r_max <= 1.0, "require 0 <= r_min < r_max <= 1"
        self.d_model, self.d_state = d_model, d_state
        self.bidirectional = bidirectional
        n_dir = 2 if bidirectional else 1

        inits = [_init_direction(d_state, d_model, r_min, r_max, max_phase) for _ in range(n_dir)]
        # parameters of both directions are stacked, first axis = direction
        names = ("nu_log", "theta_log", "gamma_log", "B_re", "B_im", "C_re", "C_im")
        for i, name in enumerate(names):
            self.register_parameter(name, nn.Parameter(torch.stack([init[i] for init in inits])))
        self.D = nn.Parameter(torch.randn(d_model))

    def log_lambda(self) -> torch.Tensor:
        """(n_directions, N) complex."""
        return torch.complex(-torch.exp(self.nu_log), torch.exp(self.theta_log))

    def forward(self, u: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        u:    (B, T, H)
        mask: (B, T) bool, True = valid. Padded positions are zeroed before the
              recurrence, so outputs at valid positions are exactly the same as
              without padding, in both directions.
        """
        in_dtype = u.dtype
        # complex arithmetic always in float32/complex64, also under autocast
        with torch.autocast(device_type=u.device.type, enabled=False):
            u = u.float()
            if mask is not None:
                u = u * mask.unsqueeze(-1).to(u.dtype)
            u_c = u.to(torch.complex64)

            log_lam = self.log_lambda()
            y = self.D * u
            for k in range(log_lam.shape[0]):
                B = torch.complex(self.B_re[k], self.B_im[k]) * torch.exp(self.gamma_log[k]).unsqueeze(-1)
                C = torch.complex(self.C_re[k], self.C_im[k])
                h = parallel_scan(log_lam[k], u_c @ B.T, reverse=(k == 1))
                y = y + (h @ C.T).real
        return y.to(in_dtype)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_state={self.d_state}, bidirectional={self.bidirectional}"

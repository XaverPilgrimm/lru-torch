"""Adding problem (Hochreiter & Schmidhuber, 1997): a classic long-range memory test.

Each sequence has two channels: random numbers in [0, 1] and a marker that is 1 at
exactly two positions. The target is the sum of the two marked numbers. A model that
cannot remember far back stays at the baseline MSE of ~0.167 (always predicting 1.0).

    uv run python examples/adding_problem.py --seq-len 1000
"""

import argparse
import time

import torch
import torch.nn.functional as F

from lru import LRUModel, param_groups


def make_batch(batch_size: int, seq_len: int, device: torch.device):
    values = torch.rand(batch_size, seq_len, device=device)
    markers = torch.zeros(batch_size, seq_len, device=device)
    first = torch.randint(0, seq_len // 2, (batch_size,), device=device)
    second = torch.randint(seq_len // 2, seq_len, (batch_size,), device=device)
    rows = torch.arange(batch_size, device=device)
    markers[rows, first] = 1.0
    markers[rows, second] = 1.0
    x = torch.stack([values, markers], dim=-1)  # (B, T, 2)
    y = values[rows, first] + values[rows, second]  # (B,)
    return x, y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=500)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    model = LRUModel(
        d_input=2, d_model=64, d_state=64, n_layers=2, d_output=1,
        readout="last", r_min=0.9, r_max=0.999,
    ).to(device)
    opt = torch.optim.AdamW(param_groups(model, lr=3e-3, weight_decay=0.0, ssm_lr_factor=0.5))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)

    print(f"seq_len={args.seq_len}  params={sum(p.numel() for p in model.parameters()):,}  baseline MSE≈0.167")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = make_batch(args.batch_size, args.seq_len, device)
        loss = F.mse_loss(model(x).squeeze(-1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  mse {loss.item():.4f}  ({time.time() - t0:.0f}s)")

    model.eval()
    with torch.no_grad():
        x, y = make_batch(1000, args.seq_len, device)
        print(f"test mse: {F.mse_loss(model(x).squeeze(-1), y).item():.4f}")


if __name__ == "__main__":
    main()

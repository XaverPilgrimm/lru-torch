import pytest
import torch

from lru import LRUModel, param_groups
from lru.layer import SSM_PARAM_NAMES

ATOL = 1e-4


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def small_model(**kw):
    defaults = dict(d_input=3, d_model=16, d_state=32, n_layers=2, d_output=5)
    return LRUModel(**{**defaults, **kw})


@pytest.mark.parametrize("readout", ["mean", "max", "last", "first", "none"])
def test_output_shapes(readout):
    model = small_model(readout=readout).eval()
    out = model(torch.randn(4, 20, 3))
    assert out.shape == ((4, 20, 5) if readout == "none" else (4, 5))


def test_token_input():
    model = small_model(vocab_size=100).eval()
    assert model(torch.randint(0, 100, (2, 30))).shape == (2, 5)


def test_feature_mode_without_head():
    model = small_model(d_output=None).eval()
    assert model(torch.randn(2, 10, 3)).shape == (2, 16)


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("readout", ["mean", "max", "last"])
def test_batch_with_padding_equals_single_sequences(bidirectional, readout):
    """A padded batch must give the same result per sequence as without padding."""
    model = small_model(bidirectional=bidirectional, readout=readout).eval()
    a, b = torch.randn(1, 25, 3), torch.randn(1, 40, 3)
    x = torch.cat([torch.cat([a, torch.randn(1, 15, 3)], dim=1), b])  # a padded with garbage
    mask = torch.ones(2, 40, dtype=torch.bool)
    mask[0, 25:] = False
    with torch.no_grad():
        out = model(x, mask)
        torch.testing.assert_close(out[0:1], model(a), atol=ATOL, rtol=ATOL)
        torch.testing.assert_close(out[1:2], model(b), atol=ATOL, rtol=ATOL)


def test_masked_batchnorm_ignores_padding_in_training():
    model = small_model(bidirectional=True)
    a = torch.randn(1, 25, 3)
    x = torch.cat([a, torch.randn(1, 15, 3) * 100], dim=1)
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[:, :25] = True
    torch.testing.assert_close(model(x, mask), model(a), atol=ATOL, rtol=ATOL)


def test_param_groups_cover_every_parameter_once():
    model = small_model(n_layers=3, bidirectional=True)
    groups = param_groups(model, lr=1e-3, weight_decay=0.05, ssm_lr_factor=0.25)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))

    ssm = next(g for g in groups if g["lr"] == pytest.approx(2.5e-4))
    assert ssm["weight_decay"] == 0.0
    assert len(ssm["params"]) == 3 * len(SSM_PARAM_NAMES)


def test_can_overfit_tiny_task():
    """Sanity check: learn the sign of the sum of a sequence."""
    model = small_model(d_input=1, d_output=2, r_min=0.9, r_max=0.999)
    x = torch.randn(64, 50, 1)
    y = (x.sum(dim=(1, 2)) > 0).long()
    opt = torch.optim.AdamW(param_groups(model, lr=3e-3, ssm_lr_factor=0.5))
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    assert acc > 0.9, acc

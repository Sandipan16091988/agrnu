"""The fused Triton kernels against the eager PyTorch AGRNU: outputs and every gradient.

On a machine without a GPU these run in Triton's CPU interpreter (see conftest.py).
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from agrnu import AGRNU, PARAM_NAMES  # noqa: E402
from agrnu.triton import FusedAGRNU, fused_available  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CASES = [
    # (units, unit_dim, norm_dim, input shape)
    (24, None, None, (37, 24)),          # rows and units not multiples of the block sizes
    (16, None, None, (3, 5, 16)),
    (100, None, None, (9, 100)),         # more units than one block
    (6, 1, None, (2, 6, 5, 5)),          # conv channels, NCHW
    (6, 1, 1, (2, 6, 5, 5)),             # with RMS norm over channels
    ((2, 4), None, -1, (3, 2, 4)),       # attention-style grid of units
    (1, None, None, (7, 13)),            # one shared set, odd size (kernel one column wide)
    (1, 1, None, (2, 3, 4, 4)),          # one shared set, unit_dim given (kernel 32 wide)
    (1, None, None, (5, 128)),           # one shared set, kernel 64 wide
]


def _pair(units, unit_dim, norm_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    eager = AGRNU(units, unit_dim=unit_dim, norm_dim=norm_dim)
    with torch.no_grad():
        for k in PARAM_NAMES:
            getattr(eager, k).add_(0.8 * torch.randn(getattr(eager, k).shape, generator=g))
    fused = FusedAGRNU(units, unit_dim=unit_dim, norm_dim=norm_dim)
    fused.load_state_dict(eager.state_dict())
    return eager.to(DEVICE), fused.to(DEVICE)


def _graph_has_kernel(y):
    seen, stack = set(), [y.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        if "AGRNUFunction" in type(fn).__name__:
            return True
        stack.extend(f for f, _ in fn.next_functions)
    return False


def test_uses_the_kernels():
    assert fused_available(torch.zeros(1, device=DEVICE))
    _, fused = _pair(8, 1, None)
    assert _graph_has_kernel(fused(torch.randn(2, 8, 3, device=DEVICE, requires_grad=True)))


@pytest.mark.parametrize("units, unit_dim, norm_dim, shape", CASES)
def test_matches_eager_forward_and_backward(units, unit_dim, norm_dim, shape):
    eager, fused = _pair(units, unit_dim, norm_dim)
    g = torch.Generator().manual_seed(1)
    x = (2.0 * torch.randn(shape, generator=g)).to(DEVICE)
    w = torch.randn(shape, generator=g).to(DEVICE)

    xe = x.clone().requires_grad_(True)
    xf = x.clone().requires_grad_(True)
    ye, yf = eager(xe), fused(xf)
    torch.testing.assert_close(yf, ye, rtol=1e-5, atol=1e-5)

    (ye * w).sum().backward()
    (yf * w).sum().backward()
    torch.testing.assert_close(xf.grad, xe.grad, rtol=1e-4, atol=1e-5)
    for k in PARAM_NAMES:
        torch.testing.assert_close(getattr(fused, k).grad, getattr(eager, k).grad, rtol=1e-4, atol=1e-4, msg=k)


def test_non_contiguous_input():
    eager, fused = _pair(8, None, None)
    x = torch.randn(8, 10, device=DEVICE).t()  # (10, 8), not contiguous
    torch.testing.assert_close(fused(x), eager(x), rtol=1e-5, atol=1e-5)


@pytest.mark.filterwarnings("ignore:overflow encountered in exp")  # interpreter only: exp(1e6) -> inf, sigmoid -> 0
def test_large_inputs_finite_and_bounded():
    eager, fused = _pair(4, None, None)
    x = torch.tensor([[-1e6, -1e3, 0.0, 1e3]] * 3, device=DEVICE)
    x.requires_grad_(True)
    y = fused(x)
    y.sum().backward()
    bound = fused.gain.abs() + torch.nn.functional.softplus(fused.c_raw)
    assert torch.isfinite(y).all() and (y.abs() <= bound + 1e-5).all()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(y, eager(x), rtol=1e-5, atol=1e-5)


def test_frozen_and_state_dict():
    f = FusedAGRNU(5, frozen=True).to(DEVICE)
    assert not any(p.requires_grad for p in f.parameters())
    x = torch.randn(3, 5, device=DEVICE, requires_grad=True)
    f(x).sum().backward()
    assert x.grad is not None
    assert set(f.state_dict()) == set(AGRNU(5).state_dict())


def test_trains():
    torch.manual_seed(0)
    x = torch.linspace(-3, 3, 64, device=DEVICE)[:, None]
    y = torch.sin(2 * x)
    model = torch.nn.Sequential(torch.nn.Linear(1, 16), FusedAGRNU(16), torch.nn.Linear(16, 1)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(150):
        loss = (model(x) - y).pow(2).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first


def test_falls_back_without_gpu_or_interpreter(monkeypatch):
    if torch.cuda.is_available():
        pytest.skip("a GPU is present, so the kernels always run")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    eager, fused = _pair(8, None, None)
    x = torch.randn(4, 8)
    assert not fused_available(x)
    torch.testing.assert_close(fused(x), eager(x))

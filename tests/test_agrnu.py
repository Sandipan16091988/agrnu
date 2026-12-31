import math

import pytest
import torch
import torch.nn as nn

import agrnu
from agrnu import AGRNU, PARAM_NAMES

# Values from the paper's own code (Computational-Morphology, agrnu_code/agrnu_core.py, v1.0.0)
# for the parameters in PAPER_PARAMS and inputs linspace(-4, 4, 5) on each of three units.
PAPER_PARAMS = dict(
    tau=[-1.0, 0.3, 2.0], p=[0.5, -0.2, 1.5], gain=[1.2, -0.7, 0.4], a=[0.8, -1.5, 0.05],
    b=[0.1, -0.3, 0.6], gamma=[1.5, 0.6, -2.0], c_raw=[0.5, 2.0, -1.0],
)
PAPER_OUT = [
    [0.9709399938583374, -1.6632261276245117, 0.6384441256523132],
    [0.8939311504364014, -0.847460150718689, 0.5994849801063538],
    [-0.17760616540908813, 0.16475966572761536, -0.1997125893831253],
    [2.087951183319092, -1.1645793914794922, -0.12621794641017914],
    [2.1709561347961426, -2.1896233558654785, -0.06196427345275879],
]


def _set(m, vals):
    with torch.no_grad():
        for k, v in vals.items():
            getattr(m, k).copy_(torch.tensor(v, dtype=getattr(m, k).dtype))


def test_matches_paper_code():
    m = AGRNU(3)
    _set(m, PAPER_PARAMS)
    z = torch.linspace(-4, 4, 5)[:, None].expand(5, 3)
    assert torch.allclose(m(z), torch.tensor(PAPER_OUT), atol=1e-6, rtol=0)


def test_seven_parameters_per_unit():
    m = AGRNU(10)
    assert [n for n, _ in m.named_parameters()] == list(PARAM_NAMES)
    assert sum(p.numel() for p in m.parameters()) == 70


@pytest.mark.parametrize(
    "units, unit_dim, shape",
    [
        (16, None, (4, 16)),
        (16, None, (2, 5, 16)),
        (8, 1, (2, 8, 6, 6)),
        (8, 1, (2, 8, 11)),
        ((2, 4), None, (3, 2, 4)),
        (1, None, (3, 7, 5)),
    ],
)
def test_shapes(units, unit_dim, shape):
    m = AGRNU(units, unit_dim=unit_dim)
    x = torch.randn(shape)
    assert m(x).shape == x.shape


def test_conv_units_are_per_channel():
    m = AGRNU(3, unit_dim=1)
    with torch.no_grad():
        m.gain.copy_(torch.tensor([0.0, 1.0, 2.0]))
        m.a.zero_()  # second arm off, so the output scales with gain
    y = m(torch.full((1, 3, 2, 2), 2.0))
    assert torch.all(y[0, 0] == 0)
    assert torch.allclose(y[0, 2], 2 * y[0, 1])


def test_wrong_unit_dims_raise():
    with pytest.raises(ValueError):
        AGRNU(16)(torch.randn(4, 15))
    with pytest.raises(ValueError):
        AGRNU(8, unit_dim=1)(torch.randn(2, 6, 8, 8))


def test_bad_args_raise():
    with pytest.raises(ValueError):
        AGRNU(0)
    with pytest.raises(ValueError):
        AGRNU(4, init={"beta": 1.0})


def test_gradcheck():
    torch.manual_seed(0)
    m = AGRNU(4).double()
    _set(m, {k: [v[0], v[1], v[2], v[0]] for k, v in PAPER_PARAMS.items()})
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    params = tuple(getattr(m, k) for k in PARAM_NAMES)
    assert torch.autograd.gradcheck(lambda x, *ps: agrnu.agrnu_fn(x, *ps), (x, *params))


def test_gradcheck_with_norm_and_conv():
    torch.manual_seed(0)
    m = AGRNU(3, unit_dim=1, norm_dim=1).double()
    x = torch.randn(2, 3, 2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(m, (x,))


def test_bounded():
    m = AGRNU(3)
    _set(m, PAPER_PARAMS)
    z = torch.tensor([-1e6, -1e3, 0.0, 1e3, 1e6])[:, None].expand(5, 3)
    y = m(z)
    bound = m.gain.abs() + torch.nn.functional.softplus(m.c_raw)
    assert torch.isfinite(y).all()
    assert (y.abs() <= bound + 1e-6).all()


def test_zero_input_with_norm_has_finite_grad():
    m = AGRNU(5, norm_dim=-1)
    x = torch.zeros(2, 5, requires_grad=True)
    m(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(getattr(m, k).grad).all() for k in PARAM_NAMES)


def test_frozen():
    m = AGRNU(4, frozen=True)
    assert not any(p.requires_grad for p in m.parameters())
    x = torch.randn(2, 4, requires_grad=True)
    m(x).sum().backward()
    assert x.grad is not None


def test_init_override_and_reset():
    m = AGRNU(4, init={"gain": 0.5})
    assert torch.all(m.gain == 0.5) and torch.all(m.c_raw == 5.0)
    with torch.no_grad():
        m.gain.fill_(9.0)
    m.reset_parameters()
    assert torch.all(m.gain == 0.5)


def test_state_dict_roundtrip():
    a, b = AGRNU(6), AGRNU(6)
    _set(a, {k: [float(i)] * 6 for i, k in enumerate(PARAM_NAMES)})
    b.load_state_dict(a.state_dict())
    x = torch.randn(3, 6)
    assert torch.equal(a(x), b(x))


def _cpu_has_softplus(dtype):
    try:
        torch.nn.functional.softplus(torch.zeros(1, dtype=dtype))
        return True
    except RuntimeError:  # e.g. float16 on CPU in PyTorch 2.0
        return False


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_dtypes(dtype):
    if not _cpu_has_softplus(dtype):
        pytest.skip(f"this PyTorch build has no CPU softplus for {dtype}")
    m = AGRNU(8).to(dtype)
    y = m(torch.randn(2, 8, dtype=dtype))
    assert y.dtype == dtype and torch.isfinite(y).all()


def test_helpers():
    model = nn.Sequential(nn.Linear(4, 8), AGRNU(8), nn.Linear(8, 2), AGRNU(2, frozen=True))
    assert [n for n, _ in agrnu.agrnu_modules(model)] == ["1", "3"]
    shape, other = agrnu.split_parameters(model)
    assert len(shape) == 14 and len(other) == 4
    groups = agrnu.param_groups(model, lr=1e-3, shape_lr=1.5e-3, weight_decay=0.01)
    assert len(groups) == 2 and len(groups[1]["params"]) == 7  # frozen unit left out
    assert groups[1]["lr"] == 1.5e-3 and groups[1]["weight_decay"] == 0.0
    shapes = agrnu.get_shapes(model)
    assert set(shapes) == {"1", "3"} and shapes["1"]["gain"].shape == (8,)
    torch.optim.Adam(groups)  # the groups are valid


def test_trains():
    torch.manual_seed(0)
    x = torch.linspace(-3, 3, 64)[:, None]
    y = torch.sin(2 * x)
    model = nn.Sequential(nn.Linear(1, 16), AGRNU(16), nn.Linear(16, 1))
    opt = torch.optim.Adam(agrnu.param_groups(model, lr=1e-2, shape_lr=1e-2))
    first = None
    for _ in range(300):
        loss = (model(x) - y).pow(2).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_repr():
    assert repr(AGRNU(4, unit_dim=1, norm_dim=1, frozen=True)) == "AGRNU(num_units=4, unit_dim=1, norm_dim=1, frozen=True)"


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
def test_torch_compile():
    m = AGRNU(16)
    x = torch.randn(4, 16)
    try:
        cm = torch.compile(m)
        out = cm(x)
    except Exception as e:  # no C++ compiler on the machine, etc.
        pytest.skip(f"torch.compile unavailable here: {type(e).__name__}")
    assert torch.allclose(out, m(x), atol=1e-6)

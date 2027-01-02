import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

import agrnu  # noqa: E402
from agrnu import AGRNU, AGRNUGLU, PARAM_NAMES, SwiGLU, glu_hidden  # noqa: E402


def test_default_hidden_is_the_usual_glu_width():
    assert glu_hidden(512) == 1408          # 8/3 * 512 = 1365.3, rounded up to a multiple of 64
    assert glu_hidden(384) == 1024
    assert AGRNUGLU(512).hidden == 1408 and SwiGLU(512, hidden=1152).hidden == 1152


def test_shapes_and_parameter_count():
    ffn = AGRNUGLU(64, hidden=96, out_dim=32)
    assert ffn(torch.randn(2, 5, 64)).shape == (2, 5, 32)
    n = sum(p.numel() for p in ffn.parameters())
    assert n == 64 * 2 * 96 + 96 * 32 + 7 * 96     # w_in, w_out, seven AGRNU parameters per gate unit
    assert sum(p.numel() for p in SwiGLU(64, hidden=96, out_dim=32).parameters()) == 64 * 2 * 96 + 96 * 32


def test_matches_the_formula():
    torch.manual_seed(0)
    ffn = AGRNUGLU(16, hidden=24)
    with torch.no_grad():
        for k in PARAM_NAMES:
            getattr(ffn.act, k).add_(0.5 * torch.randn(24))
    x = torch.randn(3, 16)
    g, up = (x @ ffn.w_in.weight.t()).chunk(2, dim=-1)
    ref = AGRNU(24)
    ref.load_state_dict(ffn.act.state_dict())
    torch.testing.assert_close(ffn(x), (ref(g) * up) @ ffn.w_out.weight.t())

    sw = SwiGLU(16, hidden=24)
    g, up = (x @ sw.w_in.weight.t()).chunk(2, dim=-1)
    torch.testing.assert_close(sw(x), (F.silu(g) * up) @ sw.w_out.weight.t())


def test_same_layout_as_swiglu():
    a = {k for k in AGRNUGLU(32, hidden=64).state_dict() if not k.startswith("act.")}
    assert a == set(SwiGLU(32, hidden=64).state_dict())


def test_gradients_and_param_groups():
    model = torch.nn.Sequential(AGRNUGLU(16, hidden=32), torch.nn.Linear(16, 4))
    model(torch.randn(8, 16)).sum().backward()
    assert all(getattr(model[0].act, k).grad is not None for k in PARAM_NAMES)
    groups = agrnu.param_groups(model, lr=3e-3, shape_lr=1.5e-3)
    assert len(groups[1]["params"]) == 7 and len(groups[0]["params"]) == 4  # w_in, w_out, Linear weight and bias


def test_agrnu_kwargs_pass_through():
    ffn = AGRNUGLU(16, hidden=32, frozen=True, init={"gain": 0.5})
    assert not ffn.act.gain.requires_grad and torch.all(ffn.act.gain == 0.5)


def test_fused_gate_matches_eager():
    pytest.importorskip("triton")
    from agrnu.triton import FusedAGRNU

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eager = AGRNUGLU(16, hidden=40).to(device)
    with torch.no_grad():
        for k in PARAM_NAMES:
            getattr(eager.act, k).add_(0.5 * torch.randn(40, device=device))
    fused = AGRNUGLU(16, hidden=40, fused=True).to(device)
    assert isinstance(fused.act, FusedAGRNU)
    fused.load_state_dict(eager.state_dict())
    x = torch.randn(3, 7, 16, device=device)
    xe, xf = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ye, yf = eager(xe), fused(xf)
    torch.testing.assert_close(yf, ye, rtol=1e-5, atol=1e-5)
    ye.square().sum().backward()
    yf.square().sum().backward()
    torch.testing.assert_close(xf.grad, xe.grad, rtol=1e-4, atol=1e-5)
    for k in PARAM_NAMES:
        torch.testing.assert_close(getattr(fused.act, k).grad, getattr(eager.act, k).grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fused.w_in.weight.grad, eager.w_in.weight.grad, rtol=1e-4, atol=1e-5)

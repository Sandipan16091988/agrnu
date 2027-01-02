import subprocess
import sys

import pytest

jax = pytest.importorskip("jax")  # before numpy: JAX brings numpy, a PyTorch-only install may not have it
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import agrnu.jax as aj  # noqa: E402

PARAM_NAMES = aj.PARAM_NAMES

# Same reference values as test_agrnu.py: from the paper's own code (agrnu_core.py, v1.0.0).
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


def x64():
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64  # older JAX
    return enable_x64()


def _get(v):
    return v.get_value() if hasattr(v, "get_value") else v.value


def _set(v, x):
    if hasattr(v, "set_value"):
        v.set_value(x)
    else:
        v.value = x


def random_params(shape, seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(0.0, 0.8, shape) for k in PARAM_NAMES}


def test_matches_paper_code():
    params = {k: jnp.asarray(v, jnp.float32) for k, v in PAPER_PARAMS.items()}
    z = jnp.broadcast_to(jnp.linspace(-4, 4, 5)[:, None], (5, 3))
    np.testing.assert_allclose(aj.apply(params, z), PAPER_OUT, atol=1e-6, rtol=0)


def test_init_params():
    p = aj.init_params((2, 3), init={"gain": 0.5})
    assert set(p) == set(PARAM_NAMES) and p["tau"].shape == (2, 3)
    assert float(p["gain"][0, 0]) == 0.5 and float(p["c_raw"][0, 0]) == 5.0
    with pytest.raises(ValueError):
        aj.init_params(0)
    with pytest.raises(ValueError):
        aj.init_params(4, init={"beta": 1.0})


CASES = [
    # (units, unit_dim, norm_dim, input shape)
    (16, None, None, (3, 5, 16)),
    (4, 1, 1, (2, 4, 3, 3)),        # PyTorch-style NCHW channels
    ((2, 4), None, -1, (3, 2, 4)),  # attention-style grid of units
    (1, None, None, (3, 7)),
]


@pytest.mark.parametrize("units, unit_dim, norm_dim, shape", CASES)
def test_outputs_and_gradients_match_pytorch(units, unit_dim, norm_dim, shape):
    torch = pytest.importorskip("torch")
    from agrnu import AGRNU

    unit_shape = (units,) if isinstance(units, int) else units
    pvals = random_params(unit_shape)
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 2.0, shape)
    w = rng.normal(0.0, 1.0, shape)

    m = AGRNU(units, unit_dim=unit_dim, norm_dim=norm_dim).double()
    with torch.no_grad():
        for k in PARAM_NAMES:
            getattr(m, k).copy_(torch.from_numpy(pvals[k]))
    xt = torch.from_numpy(x).requires_grad_(True)
    yt = m(xt)
    (yt * torch.from_numpy(w)).sum().backward()

    with x64():
        params = {k: jnp.asarray(v) for k, v in pvals.items()}

        def loss(params, x):
            return jnp.sum(aj.apply(params, x, unit_dim=unit_dim, norm_dim=norm_dim) * w)

        yj = aj.apply(params, jnp.asarray(x), unit_dim=unit_dim, norm_dim=norm_dim)
        gp, gx = jax.grad(loss, argnums=(0, 1))(params, jnp.asarray(x))
        assert yj.dtype == jnp.float64

    np.testing.assert_allclose(np.asarray(yj), yt.detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gx), xt.grad.numpy(), rtol=1e-10, atol=1e-12)
    for k in PARAM_NAMES:
        np.testing.assert_allclose(np.asarray(gp[k]), getattr(m, k).grad.numpy(), rtol=1e-10, atol=1e-12)


def test_from_torch():
    torch = pytest.importorskip("torch")
    from agrnu import AGRNU

    model = torch.nn.Sequential(torch.nn.Linear(4, 16), AGRNU(16))
    with torch.no_grad():
        for k in PARAM_NAMES:
            getattr(model[1], k).add_(torch.randn(16) * 0.5)
    params = aj.from_torch(model.state_dict(), prefix="1.")
    h = model[0](torch.randn(8, 4)).detach()
    expected = model[1](h).detach().numpy()
    np.testing.assert_allclose(np.asarray(aj.apply(params, jnp.asarray(h.numpy()))), expected, atol=1e-6, rtol=1e-6)


def test_bounded_and_finite():
    params = {k: jnp.asarray(v, jnp.float32) for k, v in PAPER_PARAMS.items()}
    z = jnp.broadcast_to(jnp.array([-1e6, -1e3, 0.0, 1e3, 1e6])[:, None], (5, 3))
    y = aj.apply(params, z)
    bound = jnp.abs(params["gain"]) + jax.nn.softplus(params["c_raw"])
    assert bool(jnp.all(jnp.isfinite(y))) and bool(jnp.all(jnp.abs(y) <= bound + 1e-6))


def test_zero_input_with_norm_has_finite_grad():
    params = aj.init_params(5)
    g = jax.grad(lambda p, x: jnp.sum(aj.apply(p, x, norm_dim=-1)), argnums=(0, 1))(params, jnp.zeros((2, 5)))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(g))


def test_wrong_unit_dims_raise():
    with pytest.raises(ValueError):
        aj.apply(aj.init_params(16), jnp.ones((4, 15)))
    with pytest.raises(ValueError):
        aj.apply(aj.init_params(8), jnp.ones((2, 6, 8, 8)), unit_dim=1)


def test_jit_and_dtypes():
    f = jax.jit(lambda p, x: aj.apply(p, x))
    x = jnp.ones((4, 8))
    assert f(aj.init_params(8), x).shape == (4, 8)
    y = aj.apply(aj.init_params(8, dtype=jnp.bfloat16), x.astype(jnp.bfloat16))
    assert y.dtype == jnp.bfloat16 and bool(jnp.all(jnp.isfinite(y)))


def test_trains():
    optax = pytest.importorskip("optax")
    key = jax.random.key(0)
    x = jnp.linspace(-3, 3, 64)[:, None]
    y = jnp.sin(2 * x)
    k1, k2 = jax.random.split(key)
    params = {"w1": jax.random.normal(k1, (1, 16)), "b1": jnp.zeros(16), "act": aj.init_params(16),
              "w2": jax.random.normal(k2, (16, 1)) * 0.25, "b2": jnp.zeros(1)}

    def loss(p):
        h = aj.apply(p["act"], x @ p["w1"] + p["b1"])
        return jnp.mean((h @ p["w2"] + p["b2"] - y) ** 2)

    opt = optax.adam(1e-2)
    state = opt.init(params)

    @jax.jit
    def step(params, state):
        l, g = jax.value_and_grad(loss)(params)
        updates, state = opt.update(g, state)
        return optax.apply_updates(params, updates), state, l

    first = float(loss(params))
    for _ in range(300):
        params, state, _ = step(params, state)
    assert float(loss(params)) < 0.2 * first


def test_linen_module():
    pytest.importorskip("flax")
    from agrnu.jax.linen import AGRNU

    m = AGRNU(num_units=3)
    z = jnp.broadcast_to(jnp.linspace(-4, 4, 5)[:, None], (5, 3))
    variables = m.init(jax.random.key(0), z)
    assert sorted(variables["params"]) == sorted(PARAM_NAMES)
    variables = {"params": {k: jnp.asarray(v, jnp.float32) for k, v in PAPER_PARAMS.items()}}
    np.testing.assert_allclose(m.apply(variables, z), PAPER_OUT, atol=1e-6, rtol=0)

    frozen = AGRNU(num_units=3, frozen=True, init_values={"gain": 0.5}).init(jax.random.key(0), z)
    assert "params" not in frozen and float(frozen["agrnu_frozen"]["gain"][0]) == 0.5

    conv = AGRNU(num_units=4, unit_dim=1, norm_dim=1)
    x = jnp.ones((2, 4, 3, 3))
    assert conv.apply(conv.init(jax.random.key(0), x), x).shape == x.shape


def test_nnx_module():
    pytest.importorskip("flax")
    from flax import nnx

    from agrnu.jax.nnx import AGRNU

    m = AGRNU(3)
    for k, v in PAPER_PARAMS.items():
        _set(getattr(m, k), jnp.asarray(v, jnp.float32))
    z = jnp.broadcast_to(jnp.linspace(-4, 4, 5)[:, None], (5, 3))
    np.testing.assert_allclose(m(z), PAPER_OUT, atol=1e-6, rtol=0)
    assert len(jax.tree_util.tree_leaves(nnx.state(m, nnx.Param))) == 7

    frozen = AGRNU(3, frozen=True, init={"gain": 0.5})
    assert len(jax.tree_util.tree_leaves(nnx.state(frozen, nnx.Param))) == 0
    assert float(_get(frozen.gain)[0]) == 0.5

    grads = nnx.grad(lambda mod: jnp.sum(mod(z)))(m)
    assert len(jax.tree_util.tree_leaves(grads)) == 7


def test_import_agrnu_jax_does_not_load_torch():
    code = "import sys, agrnu.jax; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)

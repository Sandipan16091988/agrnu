"""AGRNU for JAX.

The same formula, parameter names and initial values as the PyTorch version, so parameters move
between the two (see :func:`from_torch`). Flax modules are in ``agrnu.jax.linen`` and
``agrnu.jax.nnx``; this module needs only JAX and works with any JAX library.

    >>> import jax.numpy as jnp
    >>> from agrnu.jax import init_params, apply
    >>> params = init_params(128)
    >>> apply(params, jnp.ones((4, 128))).shape
    (4, 128)
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp

__all__ = ["agrnu", "rms_norm", "init_params", "apply", "from_torch", "PARAM_NAMES", "DEFAULT_INIT"]

PARAM_NAMES: Tuple[str, ...] = ("tau", "p", "gain", "a", "b", "gamma", "c_raw")
DEFAULT_INIT: Dict[str, float] = dict(tau=0.0, p=0.0, gain=1.0, a=1e-2, b=0.0, gamma=1.0, c_raw=5.0)

Units = Union[int, Sequence[int]]


def rms_norm(z: jax.Array, axis: int) -> jax.Array:
    """RMS-normalise ``z`` over ``axis`` (the optional stage 1 of AGRNU). No learned scale."""
    return z / (jnp.sqrt(jnp.mean(z * z, axis=axis, keepdims=True) + 1e-8) + 1e-6)


def agrnu(z, tau, p, gain, a, b, gamma, c_raw) -> jax.Array:
    """AGRNU activation. With ``u = gamma * z``, ``c = softplus(c_raw)``::

        out = gain * tanh((u - softplus(tau)) * softplus(p)) * sigmoid(u) + tanh(a * u + b) * c * tanh(u / c)

    All parameters broadcast against ``z``. The output is bounded: ``|out| < |gain| + c``.
    """
    z = z * gamma
    c = jax.nn.softplus(c_raw)
    zc = c * jnp.tanh(z / c)
    gate = jnp.tanh((z - jax.nn.softplus(tau)) * jax.nn.softplus(p))
    return gate * jax.nn.sigmoid(z) * gain + jnp.tanh(a * z + b) * zc


def unit_shape(num_units: Units) -> Tuple[int, ...]:
    shape = (int(num_units),) if isinstance(num_units, int) else tuple(int(n) for n in num_units)
    if not shape or any(n < 1 for n in shape):
        raise ValueError(f"num_units must be a positive int or a tuple of positive ints, got {num_units!r}")
    return shape


def init_values(init: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    unknown = set(init or {}) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(f"unknown parameter(s) in init: {sorted(unknown)}; expected some of {PARAM_NAMES}")
    return {**DEFAULT_INIT, **(init or {})}


def init_params(num_units: Units = 1, init: Optional[Mapping[str, float]] = None, dtype=jnp.float32) -> Dict[str, jax.Array]:
    """The seven parameters at their initial values, as a dict of arrays of shape ``num_units``."""
    shape, vals = unit_shape(num_units), init_values(init)
    return {k: jnp.full(shape, vals[k], dtype) for k in PARAM_NAMES}


def _view(t: jax.Array, ndim: int, unit_dim: Optional[int]) -> jax.Array:
    if unit_dim is None:
        return t
    d = unit_dim % ndim
    trailing = ndim - d - t.ndim
    if trailing < 0:
        raise ValueError(f"unit_dim={unit_dim} leaves no room for {t.ndim} unit dim(s) in a {ndim}-d input")
    return t.reshape(t.shape + (1,) * trailing)


def apply(params: Mapping[str, jax.Array], z: jax.Array, *, unit_dim: Optional[int] = None,
          norm_dim: Optional[int] = None) -> jax.Array:
    """Apply AGRNU with ``params`` (from :func:`init_params`) to ``z``.

    ``unit_dim``: where the units sit in ``z``. ``None`` (default): the last dimension(s), which in
    JAX's channels-last convention covers dense layers and convolutions alike. ``norm_dim``: if set,
    RMS-normalise over that dimension first.
    """
    shape = tuple(params["tau"].shape)
    if any(n != 1 for n in shape):
        k = len(shape)
        got = tuple(z.shape[-k:]) if unit_dim is None else tuple(z.shape[unit_dim % z.ndim:][:k])
        if got != shape:
            where = "last" if unit_dim is None else f"from dim {unit_dim}"
            raise ValueError(f"AGRNU expects unit dims {shape} ({where}), got input of shape {tuple(z.shape)}")
    if norm_dim is not None:
        z = rms_norm(z, norm_dim)
    return agrnu(z, *(_view(params[k], z.ndim, unit_dim) for k in PARAM_NAMES))


def from_torch(state_dict: Mapping, prefix: str = "", dtype=None) -> Dict[str, jax.Array]:
    """Convert one PyTorch AGRNU's parameters (from a ``state_dict``) to a JAX params dict.

    ``prefix`` is the module's name in the state dict, e.g. ``"1."`` for ``model[1]``.
    """
    out = {}
    for k in PARAM_NAMES:
        t = state_dict[prefix + k]
        arr = jnp.asarray(t.detach().cpu().numpy() if hasattr(t, "detach") else t)
        out[k] = arr.astype(dtype) if dtype is not None else arr
    return out

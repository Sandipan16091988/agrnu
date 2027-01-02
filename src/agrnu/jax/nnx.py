"""AGRNU as a Flax NNX module.

    >>> import jax.numpy as jnp
    >>> from agrnu.jax.nnx import AGRNU
    >>> act = AGRNU(64)
    >>> act(jnp.ones((2, 64))).shape
    (2, 64)
"""
from __future__ import annotations

from typing import Mapping, Optional

import jax.numpy as jnp
from flax import nnx

from . import PARAM_NAMES, Units, apply, init_values, unit_shape

__all__ = ["AGRNU", "FrozenShape"]


def _read(v):
    get = getattr(v, "get_value", None)  # Flax >= 0.12; older versions use .value
    return get() if get is not None else v.value


class FrozenShape(nnx.Variable):
    """Variable type for the parameters of a frozen AGRNU: not an ``nnx.Param``, so optimizers skip it."""


class AGRNU(nnx.Module):
    """Learnable activation with seven parameters per unit (Datta, 2026).

    Args:
        num_units: units, each with its own seven parameters; ``1`` shares one set. A tuple gives a grid.
        unit_dim: where the units sit in the input; ``None`` (default) means the last dimension(s).
        norm_dim: if set, RMS-normalise the input over this dimension first.
        frozen: keep the parameters at their initial values (stored as :class:`FrozenShape`, not ``nnx.Param``).
        init: optional overrides of the initial values, e.g. ``{"gain": 0.5}``.
        param_dtype: dtype of the parameters.
    """

    def __init__(self, num_units: Units = 1, *, unit_dim: Optional[int] = None, norm_dim: Optional[int] = None,
                 frozen: bool = False, init: Optional[Mapping[str, float]] = None, param_dtype=jnp.float32):
        shape, vals = unit_shape(num_units), init_values(init)
        self.unit_dim, self.norm_dim, self.frozen = unit_dim, norm_dim, frozen
        kind = FrozenShape if frozen else nnx.Param
        for k in PARAM_NAMES:
            setattr(self, k, kind(jnp.full(shape, vals[k], param_dtype)))

    def __call__(self, z):
        params = {k: _read(getattr(self, k)) for k in PARAM_NAMES}
        return apply(params, z, unit_dim=self.unit_dim, norm_dim=self.norm_dim)

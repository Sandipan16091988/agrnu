"""AGRNU as a Flax Linen module.

    >>> import jax, jax.numpy as jnp
    >>> from agrnu.jax.linen import AGRNU
    >>> act = AGRNU(num_units=64)
    >>> variables = act.init(jax.random.key(0), jnp.ones((2, 64)))
    >>> sorted(variables["params"])
    ['a', 'b', 'c_raw', 'gain', 'gamma', 'p', 'tau']
"""
from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import flax.linen as nn
import jax.numpy as jnp

from . import PARAM_NAMES, apply, unit_shape
from . import init_values as _init_values

__all__ = ["AGRNU"]


class AGRNU(nn.Module):
    """Learnable activation with seven parameters per unit (Datta, 2026).

    Attributes:
        num_units: units, each with its own seven parameters; ``1`` shares one set. A tuple gives a grid.
        unit_dim: where the units sit in the input; ``None`` (default) means the last dimension(s).
        norm_dim: if set, RMS-normalise the input over this dimension first.
        frozen: keep the parameters at their initial values. They then live in the
            ``"agrnu_frozen"`` collection instead of ``"params"``, so optimizers never see them.
        init_values: optional overrides of the initial values, e.g. ``{"gain": 0.5}``. (Called ``init``
            in the PyTorch and NNX versions; Linen modules already have an ``init`` method.)
        param_dtype: dtype of the parameters.
    """

    num_units: Union[int, Tuple[int, ...]] = 1
    unit_dim: Optional[int] = None
    norm_dim: Optional[int] = None
    frozen: bool = False
    init_values: Any = None
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, z):
        shape = unit_shape(self.num_units)
        vals = _init_values(dict(self.init_values) if self.init_values is not None else None)
        params = {}
        for k in PARAM_NAMES:
            make = lambda *_, v=vals[k]: jnp.full(shape, v, self.param_dtype)
            if self.frozen:
                params[k] = self.variable("agrnu_frozen", k, make).value
            else:
                params[k] = self.param(k, make)
        return apply(params, z, unit_dim=self.unit_dim, norm_dim=self.norm_dim)

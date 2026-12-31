"""AGRNU as a torch.nn.Module."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .functional import agrnu, rms_norm

__all__ = ["AGRNU", "PARAM_NAMES", "DEFAULT_INIT"]

PARAM_NAMES: Tuple[str, ...] = ("tau", "p", "gain", "a", "b", "gamma", "c_raw")
DEFAULT_INIT: Dict[str, float] = dict(tau=0.0, p=0.0, gain=1.0, a=1e-2, b=0.0, gamma=1.0, c_raw=5.0)


class AGRNU(nn.Module):
    r"""Learnable activation with seven parameters per unit (Datta, 2026).

    Each unit has its own ``tau, p, gain, a, b, gamma, c_raw``, so every unit can learn its own
    curve shape. See :func:`agrnu.functional.agrnu` for the formula.

    Args:
        num_units: number of units, each with its own seven parameters. ``1`` (default) shares one
            set across all inputs, like ``nn.PReLU()``. A tuple gives a grid of units, e.g.
            ``(heads, head_dim)``.
        unit_dim: the input dimension where the units start. ``None`` (default): the units are the
            last dimension(s), as for the output of ``nn.Linear``. ``1``: the channels of a
            ``(N, C, H, W)`` or ``(N, C, L)`` tensor, as after a convolution.
        norm_dim: if given, RMS-normalise the input over this dimension first (the paper's
            "stage 1"). ``None`` (default) applies no normalisation.
        frozen: if ``True``, the seven parameters stay at their initial values (no gradient).
        init: optional overrides of the initial values, e.g. ``{"gain": 0.5}``.

    Shape:
        Input: any shape whose unit dimension(s) equal ``num_units`` (any shape if ``num_units=1``).
        Output: same shape as the input.

    Examples::

        >>> act = AGRNU(256)                          # after nn.Linear(..., 256)
        >>> y = act(torch.randn(32, 256))
        >>> conv_act = AGRNU(64, unit_dim=1)          # after nn.Conv2d(..., 64, ...)
        >>> y = conv_act(torch.randn(8, 64, 28, 28))

    The parameter names match the paper's code, so its ``state_dict`` checkpoints load directly.
    """

    def __init__(
        self,
        num_units: Union[int, Sequence[int]] = 1,
        unit_dim: Optional[int] = None,
        norm_dim: Optional[int] = None,
        frozen: bool = False,
        init: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        shape = (int(num_units),) if isinstance(num_units, int) else tuple(int(n) for n in num_units)
        if not shape or any(n < 1 for n in shape):
            raise ValueError(f"num_units must be a positive int or a tuple of positive ints, got {num_units!r}")
        unknown = set(init or {}) - set(PARAM_NAMES)
        if unknown:
            raise ValueError(f"unknown parameter(s) in init: {sorted(unknown)}; expected some of {PARAM_NAMES}")
        self.unit_shape = shape
        self.unit_dim = unit_dim
        self.norm_dim = norm_dim
        self.frozen = frozen
        self._init = {**DEFAULT_INIT, **(init or {})}
        self._shared = all(n == 1 for n in shape)
        for name in PARAM_NAMES:
            self.register_parameter(name, nn.Parameter(torch.empty(shape), requires_grad=not frozen))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for name in PARAM_NAMES:
                getattr(self, name).fill_(float(self._init[name]))

    def _view(self, t: torch.Tensor, ndim: int) -> torch.Tensor:
        if self.unit_dim is None:
            return t
        d = self.unit_dim % ndim
        trailing = ndim - d - t.dim()
        if trailing < 0:
            raise ValueError(f"unit_dim={self.unit_dim} leaves no room for {t.dim()} unit dim(s) in a {ndim}-d input")
        return t.view(t.shape + (1,) * trailing)

    def _check(self, z: torch.Tensor) -> None:
        if self._shared:
            return
        k = len(self.unit_shape)
        if self.unit_dim is None:
            got = tuple(z.shape[-k:]) if z.dim() >= k else tuple(z.shape)
        else:
            d = self.unit_dim % z.dim()
            got = tuple(z.shape[d:d + k])
        if got != self.unit_shape:
            where = "last" if self.unit_dim is None else f"from dim {self.unit_dim}"
            raise ValueError(f"AGRNU expects unit dims {self.unit_shape} ({where}), got input of shape {tuple(z.shape)}")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self._check(z)
        if self.norm_dim is not None:
            z = rms_norm(z, self.norm_dim)
        n = z.dim()
        return agrnu(z, *(self._view(getattr(self, k), n) for k in PARAM_NAMES))

    def extra_repr(self) -> str:
        units = self.unit_shape[0] if len(self.unit_shape) == 1 else self.unit_shape
        parts = [f"num_units={units}"]
        if self.unit_dim is not None:
            parts.append(f"unit_dim={self.unit_dim}")
        if self.norm_dim is not None:
            parts.append(f"norm_dim={self.norm_dim}")
        if self.frozen:
            parts.append("frozen=True")
        return ", ".join(parts)

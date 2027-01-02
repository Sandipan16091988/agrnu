"""AGRNU-GLU: a gated feed-forward block like SwiGLU, with AGRNU as the gate's activation.

    SwiGLU(x)   = W_out( Swish(x W_gate) * (x W_up) )
    AGRNUGLU(x) = W_out( AGRNU(x W_gate) * (x W_up) )

``SwiGLU`` is included with exactly the same layout and parameter names (apart from AGRNU's own
parameters), so the two can be swapped in a model and compared like for like.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .module import AGRNU

__all__ = ["AGRNUGLU", "SwiGLU", "glu_hidden"]


def glu_hidden(dim: int, multiple_of: int = 64) -> int:
    """The usual GLU hidden width: 8/3 x ``dim`` (as many weights as a plain 4 x ``dim`` MLP), rounded up."""
    return multiple_of * math.ceil(8 * dim / 3 / multiple_of)


class _GLU(nn.Module):
    def __init__(self, dim: int, hidden: Optional[int], out_dim: Optional[int], bias: bool, multiple_of: int):
        super().__init__()
        self.dim = dim
        self.hidden = hidden or glu_hidden(dim, multiple_of)
        self.w_in = nn.Linear(dim, 2 * self.hidden, bias=bias)    # gate and up in one matmul: gate first, then up
        self.w_out = nn.Linear(self.hidden, out_dim or dim, bias=bias)

    def gate(self, g: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, up = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(self.gate(g) * up)


class AGRNUGLU(_GLU):
    r"""Feed-forward block ``W_out(AGRNU(x W_gate) * (x W_up))``: SwiGLU with AGRNU in place of Swish.

    Each of the ``hidden`` gate units has its own seven AGRNU parameters.

    Args:
        dim: input width.
        hidden: hidden width; default :func:`glu_hidden` (8/3 x ``dim``, rounded up to ``multiple_of``).
        out_dim: output width; default ``dim``.
        bias: biases on the projections (default ``False``, as in most modern transformers).
        fused: run the gate's AGRNU as the fused Triton kernels (:class:`agrnu.triton.FusedAGRNU`).
        multiple_of: rounding for the default hidden width.
        **agrnu_kwargs: passed to the gate's AGRNU, e.g. ``frozen=True`` or ``init={"gain": 0.5}``.

    Example::

        >>> ffn = AGRNUGLU(512)
        >>> ffn(torch.randn(2, 16, 512)).shape
        torch.Size([2, 16, 512])
    """

    def __init__(self, dim: int, hidden: Optional[int] = None, out_dim: Optional[int] = None, bias: bool = False,
                 fused: bool = False, multiple_of: int = 64, **agrnu_kwargs):
        super().__init__(dim, hidden, out_dim, bias, multiple_of)
        if fused:
            from .triton import FusedAGRNU
            self.act = FusedAGRNU(self.hidden, **agrnu_kwargs)
        else:
            self.act = AGRNU(self.hidden, **agrnu_kwargs)

    def gate(self, g: torch.Tensor) -> torch.Tensor:
        return self.act(g)


class SwiGLU(_GLU):
    """The standard SwiGLU block, with the same layout as :class:`AGRNUGLU` (for baselines)."""

    def __init__(self, dim: int, hidden: Optional[int] = None, out_dim: Optional[int] = None, bias: bool = False,
                 multiple_of: int = 64):
        super().__init__(dim, hidden, out_dim, bias, multiple_of)

    def gate(self, g: torch.Tensor) -> torch.Tensor:
        return F.silu(g)

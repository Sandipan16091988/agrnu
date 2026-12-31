"""Functional form of AGRNU.

The operations and their order are the same as in the paper's code (agrnu_core.py in
Computational-Morphology), so results match it exactly, not just approximately.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["agrnu", "rms_norm"]


def rms_norm(z: torch.Tensor, dim: int) -> torch.Tensor:
    """RMS-normalise ``z`` over ``dim`` (the optional stage 1 of AGRNU). No learned scale."""
    return z / ((z.pow(2).mean(dim, keepdim=True) + 1e-8).sqrt() + 1e-6)


def agrnu(
    z: torch.Tensor,
    tau: torch.Tensor,
    p: torch.Tensor,
    gain: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gamma: torch.Tensor,
    c_raw: torch.Tensor,
) -> torch.Tensor:
    """AGRNU activation.

    With ``u = gamma * z``, ``c = softplus(c_raw)``, threshold ``t = softplus(tau)`` and slope ``s = softplus(p)``::

        out = gain * tanh((u - t) * s) * sigmoid(u)  +  tanh(a * u + b) * c * tanh(u / c)

    The first term is a gated arm, the second a soft-clipped arm. The output is bounded:
    ``|out| <= |gain| + c`` for any input. All parameters broadcast against ``z``.
    """
    z = z * gamma
    c = F.softplus(c_raw)
    zc = c * torch.tanh(z / c)
    gate = torch.tanh((z - F.softplus(tau)) * F.softplus(p))
    return gate * torch.sigmoid(z) * gain + torch.tanh(a * z + b) * zc

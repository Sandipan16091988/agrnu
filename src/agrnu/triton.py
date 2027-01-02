"""AGRNU as fused Triton kernels, for NVIDIA (and other Triton-supported) GPUs.

``FusedAGRNU`` is a drop-in replacement for :class:`agrnu.AGRNU` with the same parameters, so
``state_dict`` checkpoints move freely between them. On a GPU it runs AGRNU as two kernels:

* forward: one pass that reads each input once and writes each output once;
* backward: one pass that computes the input gradient and all seven parameter gradients, summing
  each unit's parameter gradients inside the kernel.

Block sizes and warp counts are autotuned on first use for each GPU and input shape.

The eager version instead makes many passes over memory and stores many intermediate results. On
a CPU, or where Triton is missing, ``FusedAGRNU`` falls back to the eager formula.

    >>> from agrnu.triton import FusedAGRNU
    >>> act = FusedAGRNU(256).cuda()                  # doctest: +SKIP

Needs ``pip install triton`` (included with PyTorch's CUDA builds on Linux). Triton does not support
Windows natively; use Linux, WSL2 or Colab. ``TRITON_INTERPRET=1`` runs the kernels on a CPU, slowly,
for testing.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .functional import agrnu as _agrnu_eager
from .functional import rms_norm
from .module import AGRNU, PARAM_NAMES

__all__ = ["FusedAGRNU", "agrnu_fused", "fused_available"]


from triton.language.extra import libdevice

# In Triton's CPU interpreter (TRITON_INTERPRET=1) there is no libdevice and no GPU to autotune on, so
# the kernels use an exp-based tanh and fixed block sizes there. On a GPU they use libdevice's tanh
# and pick their block sizes and warp counts by autotuning, per GPU and shape.
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_BWD_ROWS = 64  # rows per backward program; a multiple of every backward BLOCK_R below


def _autotune(configs):
    def deco(fn):
        return fn if _INTERPRET else triton.autotune(configs=configs, key=["U", "R_KEY"])(fn)
    return deco


_FWD_CONFIGS = [triton.Config({"BLOCK_R": br, "BLOCK_U": bu}, num_warps=nw) for br, bu, nw in [
    (8, 64, 2), (16, 64, 4), (32, 64, 4), (64, 64, 8), (8, 128, 4), (16, 128, 4),
    (32, 128, 8), (16, 32, 2), (32, 32, 4), (64, 32, 4)]]
_BWD_CONFIGS = [triton.Config({"BLOCK_R": br, "BLOCK_U": bu}, num_warps=nw) for br, bu, nw in [
    (8, 32, 2), (8, 64, 2), (16, 32, 4), (16, 64, 4), (8, 128, 4), (32, 32, 4), (32, 64, 8), (16, 128, 8)]]


@triton.jit
def _tanh(x, USE_LIBDEVICE: tl.constexpr):
    if USE_LIBDEVICE:
        y = libdevice.tanh(x)
    else:
        e = tl.exp(-2.0 * tl.abs(x))  # accurate to ~1e-7 absolute in float32
        t = (1.0 - e) / (1.0 + e)
        y = tl.where(x >= 0, t, -t)
    return y


@_autotune(_FWD_CONFIGS)
@triton.jit
def _agrnu_fwd_kernel(z_ptr, out_ptr, gamma_ptr, t_ptr, s_ptr, gain_ptr, a_ptr, b_ptr, c_ptr, ic_ptr,
                      R, U, R_KEY, BLOCK_R: tl.constexpr, BLOCK_U: tl.constexpr, USE_LIBDEVICE: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.program_id(1) * BLOCK_U + tl.arange(0, BLOCK_U)
    cmask = cols < U
    mask = (rows < R)[:, None] & cmask[None, :]
    offs = rows.to(tl.int64)[:, None] * U + cols[None, :]

    z = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + cols, mask=cmask, other=1.0)[None, :]
    t = tl.load(t_ptr + cols, mask=cmask, other=0.0)[None, :]
    s = tl.load(s_ptr + cols, mask=cmask, other=0.0)[None, :]
    gain = tl.load(gain_ptr + cols, mask=cmask, other=0.0)[None, :]
    a = tl.load(a_ptr + cols, mask=cmask, other=0.0)[None, :]
    b = tl.load(b_ptr + cols, mask=cmask, other=0.0)[None, :]
    c = tl.load(c_ptr + cols, mask=cmask, other=1.0)[None, :]
    ic = tl.load(ic_ptr + cols, mask=cmask, other=1.0)[None, :]  # 1 / c

    u = z * gamma
    g1 = _tanh((u - t) * s, USE_LIBDEVICE)
    sg = tl.sigmoid(u)
    h = _tanh(a * u + b, USE_LIBDEVICE)
    r = _tanh(u * ic, USE_LIBDEVICE)
    out = g1 * sg * gain + h * (c * r)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@_autotune(_BWD_CONFIGS)
@triton.jit
def _agrnu_bwd_kernel(z_ptr, go_ptr, dz_ptr, part_ptr, gamma_ptr, t_ptr, s_ptr, gain_ptr, a_ptr, b_ptr, c_ptr,
                      ic_ptr, R, U, R_KEY, ROWS: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_U: tl.constexpr,
                      USE_LIBDEVICE: tl.constexpr):
    pid_r = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_U + tl.arange(0, BLOCK_U)
    cmask = cols < U
    gamma = tl.load(gamma_ptr + cols, mask=cmask, other=1.0)[None, :]
    t = tl.load(t_ptr + cols, mask=cmask, other=0.0)[None, :]
    s = tl.load(s_ptr + cols, mask=cmask, other=0.0)[None, :]
    gain = tl.load(gain_ptr + cols, mask=cmask, other=0.0)[None, :]
    a = tl.load(a_ptr + cols, mask=cmask, other=0.0)[None, :]
    b = tl.load(b_ptr + cols, mask=cmask, other=0.0)[None, :]
    c = tl.load(c_ptr + cols, mask=cmask, other=1.0)[None, :]
    ic = tl.load(ic_ptr + cols, mask=cmask, other=1.0)[None, :]

    # per-unit sums of the parameter gradients over this program's ROWS rows, in the order
    # gamma, t = softplus(tau), s = softplus(p), gain, a, b, c = softplus(c_raw)
    acc_gamma = tl.zeros([BLOCK_U], dtype=tl.float32)
    acc_t = tl.zeros([BLOCK_U], dtype=tl.float32)
    acc_s = tl.zeros([BLOCK_U], dtype=tl.float32)
    acc_gain = tl.zeros([BLOCK_U], dtype=tl.float32)
    acc_a = tl.zeros([BLOCK_U], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK_U], dtype=tl.float32)
    acc_c = tl.zeros([BLOCK_U], dtype=tl.float32)
    for r0 in range(0, ROWS, BLOCK_R):
        rows = pid_r * ROWS + r0 + tl.arange(0, BLOCK_R)
        mask = (rows < R)[:, None] & cmask[None, :]
        offs = rows.to(tl.int64)[:, None] * U + cols[None, :]
        z = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        u = z * gamma
        g1 = _tanh((u - t) * s, USE_LIBDEVICE)
        dg1 = 1.0 - g1 * g1
        sg = tl.sigmoid(u)
        h = _tanh(a * u + b, USE_LIBDEVICE)
        dh = 1.0 - h * h
        r = _tanh(u * ic, USE_LIBDEVICE)
        dr = 1.0 - r * r
        zc = c * r

        dout_du = gain * (dg1 * s * sg + g1 * sg * (1.0 - sg)) + dh * a * zc + h * dr
        gdu = go * dout_du
        tl.store(dz_ptr + offs, (gdu * gamma).to(dz_ptr.dtype.element_ty), mask=mask)

        gs = go * sg
        acc_gamma += tl.sum(tl.where(mask, gdu * z, 0.0), axis=0)
        acc_t += tl.sum(tl.where(mask, -gs * gain * dg1 * s, 0.0), axis=0)
        acc_s += tl.sum(tl.where(mask, gs * gain * dg1 * (u - t), 0.0), axis=0)
        acc_gain += tl.sum(tl.where(mask, gs * g1, 0.0), axis=0)
        acc_a += tl.sum(tl.where(mask, go * dh * u * zc, 0.0), axis=0)
        acc_b += tl.sum(tl.where(mask, go * dh * zc, 0.0), axis=0)
        acc_c += tl.sum(tl.where(mask, go * h * (r - dr * u * ic), 0.0), axis=0)

    base = part_ptr + pid_r.to(tl.int64) * 7 * U + cols
    tl.store(base + 0 * U, acc_gamma, mask=cmask)
    tl.store(base + 1 * U, acc_t, mask=cmask)
    tl.store(base + 2 * U, acc_s, mask=cmask)
    tl.store(base + 3 * U, acc_gain, mask=cmask)
    tl.store(base + 4 * U, acc_a, mask=cmask)
    tl.store(base + 5 * U, acc_b, mask=cmask)
    tl.store(base + 6 * U, acc_c, mask=cmask)


def _launch(kernel, grid_rows, R, U, args, **extra):
    """Launch with autotuned blocks on a GPU, or fixed ones in the interpreter."""
    r_key = triton.next_power_of_2(max(R, 1))
    if _INTERPRET:
        block_r, block_u = 16, min(64, triton.next_power_of_2(U))
        rows = grid_rows if grid_rows is not None else triton.cdiv(R, block_r)
        kernel[(rows, triton.cdiv(U, block_u))](*args, R, U, r_key, **extra, BLOCK_R=block_r, BLOCK_U=block_u,
                                                USE_LIBDEVICE=False)
    else:
        def grid(meta):
            rows = grid_rows if grid_rows is not None else triton.cdiv(R, meta["BLOCK_R"])
            return (rows, triton.cdiv(U, meta["BLOCK_U"]))
        kernel[grid](*args, R, U, r_key, **extra, USE_LIBDEVICE=True)


class _AGRNUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z2, tau, p, gain, a, b, gamma, c_raw):
        R, U = z2.shape
        t, s, c = F.softplus(tau), F.softplus(p), F.softplus(c_raw)
        prm = [x.detach().float().contiguous() for x in (gamma, t, s, gain, a, b, c)]
        prm.append(1.0 / prm[-1])  # 1 / c, so the kernels multiply instead of divide
        out = torch.empty_like(z2)
        _launch(_agrnu_fwd_kernel, None, R, U, (z2, out, *prm))
        ctx.save_for_backward(z2, tau, p, c_raw, *prm)
        ctx.param_dtype = tau.dtype
        return out

    @staticmethod
    def backward(ctx, go):
        z2, tau, p, c_raw, *prm = ctx.saved_tensors
        go = go.contiguous()
        R, U = z2.shape
        n_rows = triton.cdiv(R, _BWD_ROWS)
        dz = torch.empty_like(z2)
        part = torch.empty((n_rows, 7, U), dtype=torch.float32, device=z2.device)
        _launch(_agrnu_bwd_kernel, n_rows, R, U, (z2, go, dz, part, *prm), ROWS=_BWD_ROWS)
        d_gamma, d_t, d_s, d_gain, d_a, d_b, d_c = part.sum(0)
        d_tau = d_t * torch.sigmoid(tau.detach().float())       # softplus' = sigmoid
        d_p = d_s * torch.sigmoid(p.detach().float())
        d_craw = d_c * torch.sigmoid(c_raw.detach().float())
        pd = ctx.param_dtype
        return (dz, d_tau.to(pd), d_p.to(pd), d_gain.to(pd), d_a.to(pd), d_b.to(pd), d_gamma.to(pd), d_craw.to(pd))


def fused_available(z: torch.Tensor) -> bool:
    """Whether :func:`agrnu_fused` runs the Triton kernels for ``z`` (a GPU tensor, or ``TRITON_INTERPRET=1``)."""
    return z.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


def agrnu_fused(z: torch.Tensor, tau, p, gain, a, b, gamma, c_raw, unit_dim: Optional[int] = None) -> torch.Tensor:
    """AGRNU with the Triton kernels. The parameters have the units' shape (not broadcast views).

    ``unit_dim=None``: the units are the last dimension(s) of ``z``. Otherwise they start at
    ``unit_dim`` (e.g. ``1`` for ``(N, C, H, W)``), and ``z`` is moved to units-last for the kernel.
    Falls back to the eager formula where :func:`fused_available` is false.
    """
    params = (tau, p, gain, a, b, gamma, c_raw)
    k = tau.dim()
    n = z.dim()
    d = n - k if unit_dim is None else unit_dim % n
    if not fused_available(z):
        trailing = n - d - k
        return _agrnu_eager(z, *(x.view(x.shape + (1,) * trailing) for x in params))
    U = tau.numel()
    src = tuple(range(d, d + k))
    dst = tuple(range(n - k, n))
    zm = z if src == dst else z.movedim(src, dst)
    moved_shape = zm.shape
    z2 = zm.reshape(-1, U).contiguous()
    out = _AGRNUFunction.apply(z2, *(x.reshape(-1) for x in params)).reshape(moved_shape)
    return out if src == dst else out.movedim(dst, src)


class FusedAGRNU(AGRNU):
    """:class:`agrnu.AGRNU` running as fused Triton kernels on GPU. Same arguments and parameters."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self._check(z)
        if self.norm_dim is not None:
            z = rms_norm(z, self.norm_dim)
        params = [getattr(self, k) for k in PARAM_NAMES]
        if self._shared:
            # One shared set of parameters: lay the input out as (rows, width) with the set repeated
            # across the width, so the kernel uses whole blocks; autograd sums the repeats' gradients.
            n = z.numel()
            width = next(w for w in (64, 32, 16, 8, 4, 2, 1) if n % w == 0)
            shared = [x.reshape(1).expand(width) for x in params]
            return agrnu_fused(z.reshape(-1, width), *shared).reshape(z.shape)
        return agrnu_fused(z, *params, unit_dim=self.unit_dim)

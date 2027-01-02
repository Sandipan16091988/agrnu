# AGRNU

[![tests](https://github.com/Sandipan16091988/agrnu/actions/workflows/tests.yml/badge.svg)](https://github.com/Sandipan16091988/agrnu/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/agrnu)](https://pypi.org/project/agrnu/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25840190.svg)](https://doi.org/10.5281/zenodo.25840190)

AGRNU is a learnable activation function for PyTorch and JAX with seven parameters per unit, with
fused Triton kernels for GPUs and ONNX export. Each unit
learns its own curve shape during training, so a network's activations can be read afterwards as a
record of how it was trained (the *shape census* of the paper below).

This package is the AGRNU unit from the paper's code, made installable. It gives the same outputs
as the paper's implementation, bit for bit, and loads its checkpoints.

## Install

```bash
pip install agrnu
```

or the latest version from GitHub:

```bash
pip install git+https://github.com/Sandipan16091988/agrnu
```

It needs PyTorch 2.0 or later. For the JAX version, install the extra (JAX 0.4.35 or later, Flax 0.10
or later):

```bash
pip install "agrnu[jax]"
```

## Use

Use it like any activation, one unit per feature or channel:

```python
import torch, torch.nn as nn
from agrnu import AGRNU

mlp = nn.Sequential(nn.Linear(64, 256), AGRNU(256), nn.Linear(256, 10))

cnn = nn.Sequential(
    nn.Conv2d(1, 32, 3, padding=1), AGRNU(32, unit_dim=1),       # one unit per channel
    nn.Conv2d(32, 64, 3, stride=2), AGRNU(64, unit_dim=1),
)
```

| Argument | Meaning |
| --- | --- |
| `num_units` | number of units, each with its own seven parameters. `1` (default) shares one set, like `nn.PReLU()`. A tuple such as `(heads, head_dim)` gives a grid of units. |
| `unit_dim` | where the units sit in the input. `None` (default): the last dimension(s), as after `nn.Linear`. `1`: the channels of `(N, C, H, W)` or `(N, C, L)`, as after a convolution. |
| `norm_dim` | if set, RMS-normalise the input over this dimension first (the paper's stage 1). Default: no normalisation. |
| `frozen` | keep the parameters at their initial values (the paper's frozen-at-init control). |
| `init` | override initial values, e.g. `init={"gain": 0.5}`. |

### AGRNU-GLU: a SwiGLU-style feed-forward block

`AGRNUGLU` is SwiGLU with AGRNU in place of Swish on the gate branch, so each hidden unit's gate
learns its own curve:

```
SwiGLU(x)   = W_out( Swish(x W_gate) * (x W_up) )
AGRNUGLU(x) = W_out( AGRNU(x W_gate) * (x W_up) )
```

```python
from agrnu import AGRNUGLU, SwiGLU

ffn = AGRNUGLU(512)              # hidden width 8/3 x 512 rounded up to 1408, as for SwiGLU
ffn = AGRNUGLU(512, hidden=1152, fused=True)   # fused Triton kernels for the gate's AGRNU
baseline = SwiGLU(512, hidden=1152)            # same layout and names, for like-for-like comparisons
```

The gate and up projections are one matrix multiply (`w_in`), then `w_out`; AGRNU adds seven
parameters per hidden unit (0.2% of the block at width 512). Extra keyword arguments go to the gate's
AGRNU, e.g. `frozen=True`.

### A separate learning rate for the shape parameters

The paper trained AGRNU's parameters with their own learning rate (Adam, cosine decay from 1.5e-3
to 3e-5) and the rest of the network with another. `param_groups` sets that up:

```python
import agrnu
opt = torch.optim.Adam(agrnu.param_groups(model, lr=3e-3, shape_lr=1.5e-3))
```

`agrnu.split_parameters(model)` returns the two lists if you want to build the groups yourself.

### Reading the learned shapes

```python
shapes = agrnu.get_shapes(model)    # {module name: {"tau": tensor, "p": ..., ...}}
```

The shape census itself (classifying each unit's curve) is in the paper's code,
[Computational-Morphology](https://github.com/Sandipan16091988/Computational-Morphology).

## JAX

The JAX version has the same formula, parameter names and initial values, and matches the PyTorch
version's outputs and gradients to about 1e-12 in float64. `import agrnu.jax` does not load PyTorch.

Functions only (works with any JAX library):

```python
import jax, jax.numpy as jnp
import agrnu.jax as aj

params = aj.init_params(256)                 # dict of the seven parameters, each of shape (256,)
y = aj.apply(params, jnp.ones((32, 256)))    # optional: unit_dim=..., norm_dim=...
grads = jax.grad(lambda p, x: aj.apply(p, x).sum())(params, jnp.ones((32, 256)))
```

Flax modules, for both Flax APIs:

```python
from agrnu.jax.nnx import AGRNU              # Flax NNX
act = AGRNU(256)
y = act(jnp.ones((32, 256)))

from agrnu.jax.linen import AGRNU            # Flax Linen
act = AGRNU(num_units=256)
variables = act.init(jax.random.key(0), jnp.ones((32, 256)))
y = act.apply(variables, jnp.ones((32, 256)))
```

JAX puts channels last, so after a convolution the default `unit_dim=None` already gives one unit
per channel. A frozen unit's parameters are kept out of the optimizer: in NNX they are a
`FrozenShape` variable rather than `nnx.Param`, and in Linen they are in the `"agrnu_frozen"`
collection. In Linen, initial-value overrides are called `init_values`, because Linen modules
already have an `init` method.

To move a trained PyTorch AGRNU to JAX, convert its parameters:

```python
params = aj.from_torch(model.state_dict(), prefix="1.")   # the AGRNU at model[1]
```

If `import flax` fails with JAX 0.12, install `jax<0.12` for now: Flax 0.12.12 uses a private JAX
function that JAX 0.12 removed.

## Fused GPU kernels (Triton)

`FusedAGRNU` takes the same arguments and has the same parameters as `AGRNU`, so checkpoints load
into either one. On a GPU it runs AGRNU as two Triton kernels:

- **Forward:** one pass that reads each input once and writes each output once.
- **Backward:** one pass that computes the input gradient and all seven parameter gradients, summing
  each unit's parameter gradients inside the kernel.

```python
from agrnu.triton import FusedAGRNU

act = FusedAGRNU(256).cuda()                                 # instead of AGRNU(256)
fast = FusedAGRNU(256); fast.load_state_dict(act.state_dict())
```

It matches the eager `AGRNU`'s outputs and gradients to float32 rounding. The tests check this in
Triton's CPU interpreter on every push, and on a real GPU in the notebook below. On a CPU,
`FusedAGRNU` falls back to the eager formula. It needs Triton, which comes with PyTorch's CUDA
builds on Linux. Triton doesn't run on Windows natively, so use Linux, WSL2 or Colab.

On a Tesla T4 it is the fastest way to run AGRNU alone: for training in float32, 12x faster than
the eager version and 1.5x faster than `torch.compile` (see [Speed](#speed)). To check and time it on a
GPU yourself, open the notebook in Colab and choose Run all:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sandipan16091988/agrnu/blob/main/benchmarks/gpu_benchmark.ipynb)

## ONNX

AGRNU exports with `torch.onnx.export`, with both of PyTorch's exporters. The exported graph uses
only standard operations (tanh, sigmoid, arithmetic and, for `norm_dim`, a mean and square root), so
it runs wherever ONNX Runtime does: C++, C#, Java, JavaScript, mobile. In ONNX Runtime it matches
PyTorch to about 1e-7, at the export's batch size and others:

```python
torch.onnx.export(model.eval(), (x,), "model.onnx", dynamo=True,
                  dynamic_shapes=({0: torch.export.Dim("batch")},))
```

## The function

For an input `z`, with `u = gamma * z`, `c = softplus(c_raw)`, threshold `t = softplus(tau)` and
slope `s = softplus(p)`:

```
AGRNU(z) = gain * tanh((u - t) * s) * sigmoid(u)  +  tanh(a * u + b) * c * tanh(u / c)
```

The first term is a gated arm and the second a soft-clipped arm. The output is bounded,
`|AGRNU(z)| < |gain| + c`, for any input.

| Parameter | Role | Initial value |
| --- | --- | --- |
| `gamma` | input scale | 1 |
| `tau` | gate threshold, through softplus | 0 |
| `p` | gate slope, through softplus | 0 |
| `gain` | height of the gated arm | 1 |
| `a` | slope of the second arm's tanh factor | 0.01 |
| `b` | offset of the second arm's tanh factor | 0 |
| `c_raw` | clip level of the second arm, `c = softplus(c_raw)` | 5 |

The functional form is `agrnu.agrnu_fn(z, tau, p, gain, a, b, gamma, c_raw)`.

## Loading the paper's checkpoints

The parameter names are the paper's, so a checkpoint loads into the same network built with this
package's `AGRNU`. The paper's `make_act(act, shape, norm_dim, spatial)` corresponds to
`AGRNU(shape, unit_dim=1 if spatial else None, norm_dim=norm_dim)`. With that swap, the paper's
SeqNet, CNN, transformer and TCN load their checkpoints with `strict=True` and give identical outputs.

## Speed

AGRNU does more work than a fixed activation: three tanh and a sigmoid per element, against one
erf for GELU, plus gradients for its own parameters. How much that costs depends a lot on how it
is run.

### On a GPU (Tesla T4)

From the [Colab notebook](https://colab.research.google.com/github/Sandipan16091988/agrnu/blob/main/benchmarks/gpu_benchmark.ipynb) (PyTorch 2.14, Triton 3.8, JAX 0.11), as a multiple of GELU's
time; median of 50 passes. The full output is in
[`benchmarks/results/T4_tuned_kernels_2027-01-02.md`](benchmarks/results/T4_tuned_kernels_2027-01-02.md).

| | Eager PyTorch | `torch.compile` | Fused Triton (`FusedAGRNU`) | JAX (`jit`) |
| --- | --- | --- | --- | --- |
| Activation alone, (4096, 4096), training, float32 | 19.5x | 2.5x | **1.6x** | 2.8x |
| Activation alone, (4096, 4096), training, float16 | 15.6x | 3.5x | **2.4x** | |
| Activation alone, (4096, 4096), inference, float32 | 15.9x | 2.9x | **1.8x** | |
| MLP block 1024 → 4096 → 1024, batch 4096, training, float32 | 1.5x | **1.0x** | 1.1x | 1.2x |
| MLP block, training, float16 | 2.4x | 1.2x | **1.1x** | |
| MLP block, inference, float32 | 1.4x | **1.0x** | **1.0x** | |

Training means forward plus backward with gradients for all weights. On the activation alone in
float32, the fused kernels take 2.6 ms against 3.9 ms for `torch.compile` and 30 ms eager, and
eager PyTorch allocates 704 MB per step there, against 128 MB for `torch.compile` and 135 MB for
the fused kernels. Inside
a whole MLP block, where the matrix multiplies dominate, the fused kernels and `torch.compile` both
bring AGRNU to within 0–20% of GELU; the differences between them there are within the run-to-run
variation, which was up to about 10% between runs.

So on an NVIDIA GPU, use `FusedAGRNU`, or `torch.compile` your model; avoid eager AGRNU for large
models. These are one GPU's numbers; other GPUs will differ.

### On a CPU

Timed on a 2-thread cloud CPU (PyTorch 2.16, JAX 0.11.2), forward plus backward, median of 30
passes. This machine is shared, so the numbers vary by about 20% between runs.

| | PyTorch | `torch.compile` | JAX (`jit`) |
| --- | --- | --- | --- |
| Activation alone, (256, 1024) | 6.9x | 5.8x | 8.0x |
| Activation alone, (2048, 4096) | 22x | 17x | 8.8x |
| MLP block 1024 → 4096 → 1024, batch 512 | 1.2–1.3x | | 1.2–1.3x |

### Measure your own machine

```bash
python benchmarks/benchmark.py                   # PyTorch; on a GPU also the fused Triton kernels
python benchmarks/benchmark.py --mlp             # a whole MLP block
python benchmarks/benchmark.py --forward-only    # inference only
python benchmarks/benchmark_jax.py               # JAX (also takes --mlp)
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests check the outputs against values from the paper's code, gradients (`gradcheck`), the
output bound, dtypes, `torch.compile`, and that a small network trains. With JAX installed, they
also check the JAX version against the PyTorch one, outputs and gradients, and both Flax modules.
With Triton installed, they check the fused kernels' outputs and gradients against the eager version
(in Triton's CPU interpreter if there is no GPU), and with ONNX Runtime installed, the ONNX export.

## Citing

If you use AGRNU, please cite the paper:

> Sandipan Datta (2026). *Computational Morphology: Learned Activation Shapes Record How a Network
> Was Trained.* Preprint, Zenodo. https://doi.org/10.5281/zenodo.25568446

To cite this package itself, use its Zenodo DOI, https://doi.org/10.5281/zenodo.25840190, which
always points to the latest version. To cite version 0.2.0 exactly: https://doi.org/10.5281/zenodo.25888141.

`CITATION.cff` has the details. The paper's code and run records are on Zenodo:
https://doi.org/10.5281/zenodo.25557837 (code) and https://doi.org/10.5281/zenodo.25557987 (runs).

## Use of AI

This package was assembled with Claude (Anthropic) from the AGRNU unit in the paper's code.

## License

MIT, see `LICENSE`.

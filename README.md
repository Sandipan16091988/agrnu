# AGRNU

[![tests](https://github.com/Sandipan16091988/agrnu/actions/workflows/tests.yml/badge.svg)](https://github.com/Sandipan16091988/agrnu/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/agrnu)](https://pypi.org/project/agrnu/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25840190.svg)](https://doi.org/10.5281/zenodo.25840190)

AGRNU is a learnable activation function for PyTorch with seven parameters per unit. Each unit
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

It needs PyTorch 2.0 or later.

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

AGRNU does more work than a fixed activation: several tanh and sigmoid terms per element, plus
gradients for its own parameters. Forward plus backward on a (256, 1024) tensor, on a 2-thread
cloud CPU with PyTorch 2.16:

| Activation | ms | vs GELU |
| --- | --- | --- |
| GELU | 0.53 | 1.0x |
| SiLU | 0.26 | 0.5x |
| Mish | 1.48 | 2.8x |
| AGRNU | 2.70 | 5.1x |
| AGRNU, `torch.compile` | 2.65 | 5.0x |

Numbers differ by machine; run `python benchmarks/benchmark.py` to measure yours (it includes CUDA
if a GPU is present).

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests check the outputs against values from the paper's code, gradients (`gradcheck`), the
output bound, dtypes, `torch.compile`, and that a small network trains.

## Citing

If you use AGRNU, please cite the paper:

> Sandipan Datta (2026). *Computational Morphology: Learned Activation Shapes Record How a Network
> Was Trained.* Preprint, Zenodo. https://doi.org/10.5281/zenodo.25568446

To cite this package itself, use its Zenodo DOI, https://doi.org/10.5281/zenodo.25840190, which
always points to the latest version (version 0.1.0: https://doi.org/10.5281/zenodo.25840191).

`CITATION.cff` has the details. The paper's code and run records are on Zenodo:
https://doi.org/10.5281/zenodo.25557837 (code) and https://doi.org/10.5281/zenodo.25557987 (runs).

## Use of AI

This package was assembled with Claude (Anthropic) from the AGRNU unit in the paper's code.

## License

MIT, see `LICENSE`.

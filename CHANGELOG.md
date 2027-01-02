# Changelog

## 0.3.0 (unreleased)

- `AGRNUGLU`: a SwiGLU-style feed-forward block with AGRNU on the gate branch
  (`W_out(AGRNU(x W_gate) * (x W_up))`), with a `fused=True` option for the Triton kernels, and
  `SwiGLU` with the same layout for like-for-like baselines; `glu_hidden` gives the usual 8/3 width.

## 0.2.0 (2027-01-02)

- JAX version: `agrnu.jax` (functions, needs only JAX), `agrnu.jax.linen` and `agrnu.jax.nnx` (Flax
  modules). Same formula, parameter names and initial values as the PyTorch version; matches its
  outputs and gradients to about 1e-12 in float64. `agrnu.jax.from_torch` converts PyTorch parameters.
- `import agrnu.jax` no longer loads PyTorch: the top-level PyTorch names are loaded on first use.
- Benchmarks: `benchmarks/benchmark_jax.py`, and a `--mlp` mode in both benchmark scripts that times
  a transformer-style MLP block.
- New optional extra: `pip install "agrnu[jax]"`.
- Fused Triton GPU kernels: `agrnu.triton.FusedAGRNU`, a drop-in for `AGRNU` with the same parameters.
  One forward pass; one backward pass for the input gradient and all seven parameter gradients.
  Matches the eager version to float32 rounding; tested in Triton's CPU interpreter.
- ONNX export tested: both PyTorch exporters, checked in ONNX Runtime.
- `benchmarks/gpu_benchmark.ipynb`: a Colab notebook that checks the kernels on a GPU and times them.
  On a Tesla T4 the tuned kernels run the activation alone at 1.6x GELU's time (training, float32),
  against 2.5x for `torch.compile` and 19.5x eager; results in `benchmarks/results/`.

## 0.1.0 (2026-12-31)

First release: the AGRNU unit from the paper's code (Computational-Morphology v1.0.0) as an
installable package, with the same outputs and parameter names; `param_groups`,
`split_parameters`, `get_shapes` and `agrnu_modules` helpers; tests and a speed benchmark.

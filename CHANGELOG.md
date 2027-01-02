# Changelog

## 0.2.0 (2027-01-02)

- JAX version: `agrnu.jax` (functions, needs only JAX), `agrnu.jax.linen` and `agrnu.jax.nnx` (Flax
  modules). Same formula, parameter names and initial values as the PyTorch version; matches its
  outputs and gradients to about 1e-12 in float64. `agrnu.jax.from_torch` converts PyTorch parameters.
- `import agrnu.jax` no longer loads PyTorch: the top-level PyTorch names are loaded on first use.
- Benchmarks: `benchmarks/benchmark_jax.py`, and a `--mlp` mode in both benchmark scripts that times
  a transformer-style MLP block.
- New optional extra: `pip install "agrnu[jax]"`.

## 0.1.0 (2026-12-31)

First release: the AGRNU unit from the paper's code (Computational-Morphology v1.0.0) as an
installable package, with the same outputs and parameter names; `param_groups`,
`split_parameters`, `get_shapes` and `agrnu_modules` helpers; tests and a speed benchmark.

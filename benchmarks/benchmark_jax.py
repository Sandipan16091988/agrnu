"""Time AGRNU against GELU, SiLU and Mish in JAX: jit-compiled forward + backward on one (batch, features) array.

    pip install "agrnu[jax]"
    python benchmarks/benchmark_jax.py
    python benchmarks/benchmark_jax.py --batch 2048 --features 4096
    python benchmarks/benchmark_jax.py --mlp      # a transformer-style MLP block instead of the activation alone

AGRNU's timing includes the gradients of its own seven parameters per unit. GELU is timed both
exact (erf, PyTorch's default) and with the tanh approximation (JAX's default).
"""
import argparse
import statistics
import time

import jax
import jax.numpy as jnp

import agrnu.jax as aj


def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))


def time_fb(step, args, iters, warmup):
    for _ in range(warmup):
        jax.block_until_ready(step(*args))
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(step(*args))
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--features", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--mlp", action="store_true",
                    help="time Dense(features, 4*features) -> activation -> Dense back, with all weights' gradients")
    args = ap.parse_args()

    d = args.features
    width = 4 * d if args.mlp else d
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(k0, (args.batch, d))
    params = aj.init_params(width)
    w = {"w1": jax.random.normal(k1, (d, width)) / d ** 0.5, "b1": jnp.zeros(width),
         "w2": jax.random.normal(k2, (width, d)) / width ** 0.5, "b2": jnp.zeros(d)}

    def block(f):
        if not args.mlp:
            return lambda w, x, *extra: f(x, *extra)
        return lambda w, x, *extra: f(x @ w["w1"] + w["b1"], *extra) @ w["w2"] + w["b2"]
    fixed = {
        "GELU (exact)": lambda x: jax.nn.gelu(x, approximate=False),
        "GELU (tanh approx.)": lambda x: jax.nn.gelu(x, approximate=True),
        "SiLU": jax.nn.silu,
        "Mish": mish,
    }
    what = f"MLP block {d}->{width}->{d}" if args.mlp else "activation"
    print(f"jax {jax.__version__} on {jax.devices()[0].platform}, {what}, input ({args.batch}, {d}), "
          f"median of {args.iters} jit-compiled forward+backward passes")
    base = None
    for name, f in fixed.items():
        g = block(f)
        step = jax.jit(jax.grad(lambda w, x, g=g: jnp.sum(g(w, x)), argnums=(0, 1)))
        ms = time_fb(step, (w, x), args.iters, args.warmup)
        base = base or ms
        print(f"  {name:22s} {ms:8.3f} ms   {ms / base:5.1f}x GELU")
    g = block(lambda h, p: aj.apply(p, h))
    step = jax.jit(jax.grad(lambda w, x, p: jnp.sum(g(w, x, p)), argnums=(0, 1, 2)))
    ms = time_fb(step, (w, x, params), args.iters, args.warmup)
    print(f"  {'AGRNU':22s} {ms:8.3f} ms   {ms / base:5.1f}x GELU")


if __name__ == "__main__":
    main()

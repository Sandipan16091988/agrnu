"""Time AGRNU against GELU, SiLU and Mish: forward + backward on one (batch, features) tensor.

    python benchmarks/benchmark.py                 # CPU, and CUDA if available
    python benchmarks/benchmark.py --batch 512 --features 2048 --no-compile
    python benchmarks/benchmark.py --mlp      # a transformer-style MLP block instead of the activation alone
    python benchmarks/benchmark.py --device cuda --dtype float16
    python benchmarks/benchmark.py --forward-only       # inference only

On a GPU with Triton installed, this also times agrnu.triton.FusedAGRNU, the fused kernels.
"""
import argparse
import statistics
import time

import torch
import torch.nn as nn

from agrnu import AGRNU

try:
    from agrnu.triton import FusedAGRNU
except ImportError:  # no Triton
    FusedAGRNU = None


def time_fb(module, x, iters, warmup, forward_only=False):
    def step():
        if forward_only:
            with torch.no_grad():
                module(x)
            return
        x.grad = None
        module(x).sum().backward()
    for _ in range(warmup):
        step()
    if x.is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step()
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def peak_mb(module, x, forward_only=False):
    """GPU memory that one step allocates on top of what is already there (activations kept for backward, gradients)."""
    torch.cuda.synchronize()
    x.grad = None
    module.zero_grad(set_to_none=True)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if forward_only:
        with torch.no_grad():
            module(x)
    else:
        module(x).sum().backward()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--features", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", choices=["cpu", "cuda", "all"], default="all")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    ap.add_argument("--forward-only", action="store_true", help="time inference: the forward pass, without gradients")
    ap.add_argument("--mlp", action="store_true",
                    help="time Linear(features, 4*features) -> activation -> Linear back, with all weights' gradients")
    args = ap.parse_args()

    devices = {"cpu": ["cpu"], "cuda": ["cuda"], "all": ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])}[args.device]
    dtype = getattr(torch, args.dtype)
    what = f"MLP block {args.features}->{4 * args.features}->{args.features}" if args.mlp else "activation"
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, {what}, input ({args.batch}, {args.features}), "
          f"{args.dtype}, median of {args.iters} {'forward' if args.forward_only else 'forward+backward'} passes")
    for dev in devices:
        x = torch.randn(args.batch, args.features, device=dev, dtype=dtype, requires_grad=True)
        width = 4 * args.features if args.mlp else args.features
        make = {"GELU": nn.GELU, "SiLU": nn.SiLU, "Mish": nn.Mish, "AGRNU": lambda: AGRNU(width)}
        wrap = (lambda a: nn.Sequential(nn.Linear(args.features, width), a, nn.Linear(width, args.features))) if args.mlp else (lambda a: a)
        acts = {k: wrap(f()) for k, f in make.items()}
        if not args.no_compile and hasattr(torch, "compile"):
            acts["AGRNU (torch.compile)"] = torch.compile(wrap(AGRNU(width)))
        if dev == "cuda" and FusedAGRNU is not None:
            acts["AGRNU (fused Triton)"] = wrap(FusedAGRNU(width))
        acts = {k: m.to(dev, dtype) for k, m in acts.items()}
        base = None
        name = torch.cuda.get_device_name() if dev == "cuda" else "CPU"
        print(f"\n{dev} ({name}):")
        for name, m in acts.items():
            ms = time_fb(m, x, args.iters, args.warmup, args.forward_only)
            base = base or ms
            mem = f"   peak {peak_mb(m, x, args.forward_only):7.1f} MB" if dev == "cuda" else ""
            print(f"  {name:24s} {ms:8.3f} ms   {ms / base:5.1f}x GELU{mem}")


if __name__ == "__main__":
    main()

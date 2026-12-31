"""Time AGRNU against GELU, SiLU and Mish: forward + backward on one (batch, features) tensor.

    python benchmarks/benchmark.py                 # CPU, and CUDA if available
    python benchmarks/benchmark.py --batch 512 --features 2048 --no-compile
"""
import argparse
import statistics
import time

import torch
import torch.nn as nn

from agrnu import AGRNU


def time_fb(module, x, iters, warmup):
    def step():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--features", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, input ({args.batch}, {args.features}), "
          f"median of {args.iters} forward+backward passes")
    for dev in devices:
        x = torch.randn(args.batch, args.features, device=dev, requires_grad=True)
        acts = {"GELU": nn.GELU(), "SiLU": nn.SiLU(), "Mish": nn.Mish(), "AGRNU": AGRNU(args.features)}
        if not args.no_compile and hasattr(torch, "compile"):
            acts["AGRNU (torch.compile)"] = torch.compile(AGRNU(args.features))
        acts = {k: m.to(dev) for k, m in acts.items()}
        base = None
        print(f"\n{dev}:")
        for name, m in acts.items():
            ms = time_fb(m, x, args.iters, args.warmup)
            base = base or ms
            print(f"  {name:24s} {ms:8.3f} ms   {ms / base:5.1f}x GELU")


if __name__ == "__main__":
    main()

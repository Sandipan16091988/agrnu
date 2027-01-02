# GPU run with the tuned kernels: Tesla T4 (Colab), 2027-01-02

Run by Sandipan Datta with `benchmarks/gpu_benchmark.ipynb` at commit cff479d: the fused Triton
kernels after tuning (autotuned blocks, libdevice tanh, no spills). Software: PyTorch 2.14.1+cu130,
Triton 3.8.0, JAX 0.11.1. Median of 50 passes; `peak` is the GPU memory one step allocates.

All 39 GPU tests passed: the compiled kernels match the eager AGRNU's outputs and gradients.
On (4096, 4096) in float32, forward plus backward, the fused kernels took 2.56 ms, against 7.40 ms
for the first version (see T4_run1_2027-01-02.md), 3.89 ms for `torch.compile` and 30.45 ms eager.

```
$ !nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import torch, triton
print("torch", torch.__version__, "| triton", triton.__version__, "| CUDA available:", torch.cuda.is_available())

name, memory.total [MiB], driver_version
Tesla T4, 15360 MiB, 580.82.07
torch 2.14.1+cu130 | triton 3.8.0 | CUDA available: True
```

```
$ # Always a fresh copy, so a re-run in the same Colab session gets the newest code
!rm -rf agrnu && git clone -q https://github.com/Sandipan16091988/agrnu
!git -C agrnu log -1 --format='Testing commit %h (%ci): %s'
!pip install -q -e ./agrnu pytest

Testing commit cff479d (2027-01-02 08:03:58 +0530): Notebook: always clone fresh and print the commit under test
```

```
$ !cd agrnu && python -m pytest -q tests/test_agrnu.py tests/test_triton.py

.......................................s                                 [100%]
39 passed, 1 skipped in 83.18s (0:01:23)
```

```
$ !cd agrnu && python benchmarks/benchmark.py --device cuda --batch 256 --features 1024
!cd agrnu && python benchmarks/benchmark.py --device cuda --batch 4096 --features 4096

torch 2.14.1+cu130, 1 CPU threads, activation, input (256, 1024), float32, median of 50 forward+backward passes

cuda (Tesla T4):
  GELU                        0.357 ms     1.0x GELU   peak     1.0 MB
  SiLU                        0.351 ms     1.0x GELU   peak     1.0 MB
  Mish                        0.358 ms     1.0x GELU   peak     1.0 MB
  AGRNU                       1.400 ms     3.9x GELU   peak    11.0 MB
  AGRNU (torch.compile)       1.224 ms     3.4x GELU   peak     6.1 MB
  AGRNU (fused Triton)        1.342 ms     3.8x GELU   peak     2.2 MB
torch 2.14.1+cu130, 1 CPU threads, activation, input (4096, 4096), float32, median of 50 forward+backward passes

cuda (Tesla T4):
  GELU                        1.558 ms     1.0x GELU   peak    64.0 MB
  SiLU                        1.527 ms     1.0x GELU   peak    64.0 MB
  Mish                        1.512 ms     1.0x GELU   peak    64.0 MB
  AGRNU                      30.452 ms    19.5x GELU   peak   704.0 MB
  AGRNU (torch.compile)       3.892 ms     2.5x GELU   peak   128.1 MB
  AGRNU (fused Triton)        2.563 ms     1.6x GELU   peak   135.2 MB
```

```
$ !cd agrnu && python benchmarks/benchmark.py --device cuda --forward-only --batch 4096 --features 4096
!cd agrnu && python benchmarks/benchmark.py --device cuda --forward-only --mlp --batch 4096 --features 1024

torch 2.14.1+cu130, 1 CPU threads, activation, input (4096, 4096), float32, median of 50 forward passes

cuda (Tesla T4):
  GELU                        0.590 ms     1.0x GELU   peak    64.0 MB
  SiLU                        0.631 ms     1.1x GELU   peak    64.0 MB
  Mish                        0.615 ms     1.0x GELU   peak    64.0 MB
  AGRNU                       9.372 ms    15.9x GELU   peak   384.0 MB
  AGRNU (torch.compile)       1.684 ms     2.9x GELU   peak    64.0 MB
  AGRNU (fused Triton)        1.034 ms     1.8x GELU   peak    64.1 MB
torch 2.14.1+cu130, 1 CPU threads, MLP block 1024->4096->1024, input (4096, 1024), float32, median of 50 forward passes

cuda (Tesla T4):
  GELU                       17.944 ms     1.0x GELU   peak   128.0 MB
  SiLU                       18.072 ms     1.0x GELU   peak   128.0 MB
  Mish                       18.253 ms     1.0x GELU   peak   128.0 MB
  AGRNU                      25.522 ms     1.4x GELU   peak   448.0 MB
  AGRNU (torch.compile)      18.825 ms     1.0x GELU   peak    80.0 MB
  AGRNU (fused Triton)       18.601 ms     1.0x GELU   peak   128.1 MB
```

```
$ !cd agrnu && python benchmarks/benchmark.py --device cuda --mlp --batch 4096 --features 1024

torch 2.14.1+cu130, 1 CPU threads, MLP block 1024->4096->1024, input (4096, 1024), float32, median of 50 forward+backward passes

cuda (Tesla T4):
  GELU                       52.143 ms     1.0x GELU   peak   224.0 MB
  SiLU                       52.602 ms     1.0x GELU   peak   224.0 MB
  Mish                       53.285 ms     1.0x GELU   peak   224.0 MB
  AGRNU                      79.276 ms     1.5x GELU   peak   804.1 MB
  AGRNU (torch.compile)      52.626 ms     1.0x GELU   peak   224.0 MB
  AGRNU (fused Triton)       54.846 ms     1.1x GELU   peak   224.1 MB
```

```
$ !cd agrnu && python benchmarks/benchmark.py --device cuda --dtype float16 --batch 4096 --features 4096
!cd agrnu && python benchmarks/benchmark.py --device cuda --dtype float16 --mlp --batch 4096 --features 1024

torch 2.14.1+cu130, 1 CPU threads, activation, input (4096, 4096), float16, median of 50 forward+backward passes

cuda (Tesla T4):
  GELU                        1.087 ms     1.0x GELU   peak    32.0 MB
  SiLU                        1.044 ms     1.0x GELU   peak    32.0 MB
  Mish                        1.305 ms     1.2x GELU   peak    32.0 MB
  AGRNU                      16.928 ms    15.6x GELU   peak   352.0 MB
  AGRNU (torch.compile)       3.851 ms     3.5x GELU   peak    64.1 MB
  AGRNU (fused Triton)        2.579 ms     2.4x GELU   peak    71.3 MB
torch 2.14.1+cu130, 1 CPU threads, MLP block 1024->4096->1024, input (4096, 1024), float16, median of 50 forward+backward passes

cuda (Tesla T4):
  GELU                       10.881 ms     1.0x GELU   peak   112.0 MB
  SiLU                       10.882 ms     1.0x GELU   peak   112.0 MB
  Mish                       11.227 ms     1.0x GELU   peak   112.0 MB
  AGRNU                      25.708 ms     2.4x GELU   peak   412.0 MB
  AGRNU (torch.compile)      12.732 ms     1.2x GELU   peak   112.0 MB
  AGRNU (fused Triton)       12.432 ms     1.1x GELU   peak   112.1 MB
```

```
$ import jax
print("jax", jax.__version__, jax.devices())
if any(d.platform == "gpu" for d in jax.devices()):
    !cd agrnu && python benchmarks/benchmark_jax.py --batch 4096 --features 4096
    !cd agrnu && python benchmarks/benchmark_jax.py --mlp --batch 4096 --features 1024
else:
    print("This runtime's JAX has no GPU; skipping.")

jax 0.11.1 [CudaDevice(id=0)]
jax 0.11.1 on gpu, activation, input (4096, 4096), median of 50 jit-compiled forward+backward passes
  GELU (exact)              1.697 ms     1.0x GELU
  GELU (tanh approx.)       1.415 ms     0.8x GELU
  SiLU                      1.355 ms     0.8x GELU
  Mish                      1.693 ms     1.0x GELU
  AGRNU                     4.765 ms     2.8x GELU
jax 0.11.1 on gpu, MLP block 1024->4096->1024, input (4096, 1024), median of 50 jit-compiled forward+backward passes
  GELU (exact)             45.319 ms     1.0x GELU
  GELU (tanh approx.)      45.854 ms     1.0x GELU
  SiLU                     45.870 ms     1.0x GELU
  Mish                     47.991 ms     1.1x GELU
  AGRNU                    52.316 ms     1.2x GELU
```

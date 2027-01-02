import os

# Without a GPU, run the Triton kernels in Triton's CPU interpreter, so tests/test_triton.py still
# checks them. This has to happen before Triton compiles anything, hence here.
try:
    import torch

    if not torch.cuda.is_available():
        os.environ.setdefault("TRITON_INTERPRET", "1")
except ImportError:
    pass

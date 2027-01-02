"""AGRNU: a learnable activation with seven parameters per unit.

PyTorch (the names below):

    >>> import torch, agrnu
    >>> act = agrnu.AGRNU(128)
    >>> act(torch.randn(4, 128)).shape
    torch.Size([4, 128])

Feed-forward blocks: ``agrnu.AGRNUGLU`` (SwiGLU with AGRNU on the gate) and ``agrnu.SwiGLU``.

Fused GPU kernels: ``agrnu.triton.FusedAGRNU`` (needs Triton).

JAX: ``agrnu.jax`` (functions), ``agrnu.jax.linen`` and ``agrnu.jax.nnx`` (Flax modules).

PyTorch is imported only when one of the names below is first used, so ``import agrnu.jax``
does not load it.
"""
import importlib

__version__ = "0.3.0.dev0"

_TORCH_NAMES = {
    "AGRNU": "module",
    "PARAM_NAMES": "module",
    "DEFAULT_INIT": "module",
    "agrnu_fn": "functional",
    "rms_norm": "functional",
    "agrnu_modules": "utils",
    "split_parameters": "utils",
    "param_groups": "utils",
    "get_shapes": "utils",
    "AGRNUGLU": "glu",
    "SwiGLU": "glu",
    "glu_hidden": "glu",
}
_SUBMODULES = {"functional", "module", "utils", "glu", "jax", "triton"}

__all__ = ["AGRNU", "AGRNUGLU", "SwiGLU", "glu_hidden", "agrnu_fn", "rms_norm", "PARAM_NAMES", "DEFAULT_INIT",
           "agrnu_modules", "split_parameters", "param_groups", "get_shapes", "__version__"]


def __getattr__(name):
    if name in _TORCH_NAMES:
        mod = importlib.import_module(f".{_TORCH_NAMES[name]}", __name__)
        value = getattr(mod, "agrnu" if name == "agrnu_fn" else name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'agrnu' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_TORCH_NAMES) | _SUBMODULES)

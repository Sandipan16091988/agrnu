"""AGRNU: a learnable activation with seven parameters per unit.

    >>> import torch, agrnu
    >>> act = agrnu.AGRNU(128)
    >>> act(torch.randn(4, 128)).shape
    torch.Size([4, 128])
"""
from .functional import agrnu as agrnu_fn, rms_norm
from .module import AGRNU, DEFAULT_INIT, PARAM_NAMES
from .utils import agrnu_modules, get_shapes, param_groups, split_parameters

__version__ = "0.1.0"

__all__ = [
    "AGRNU",
    "agrnu_fn",
    "rms_norm",
    "PARAM_NAMES",
    "DEFAULT_INIT",
    "agrnu_modules",
    "split_parameters",
    "param_groups",
    "get_shapes",
    "__version__",
]

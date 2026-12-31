"""Helpers for models that use AGRNU."""
from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import torch
import torch.nn as nn

from .module import AGRNU, PARAM_NAMES

__all__ = ["agrnu_modules", "split_parameters", "param_groups", "get_shapes"]


def agrnu_modules(model: nn.Module) -> Iterator[Tuple[str, AGRNU]]:
    """Yield ``(name, module)`` for every AGRNU in ``model``."""
    for name, m in model.named_modules():
        if isinstance(m, AGRNU):
            yield name, m


def split_parameters(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Return ``(shape_params, other_params)``: AGRNU's own parameters, and all the rest of the model's."""
    shape = [p for _, m in agrnu_modules(model) for p in m.parameters(recurse=False)]
    ids = {id(p) for p in shape}
    other = [p for p in model.parameters() if id(p) not in ids]
    return shape, other


def param_groups(model: nn.Module, lr: float, shape_lr: float, **kwargs) -> List[dict]:
    """Optimizer parameter groups with a separate learning rate for AGRNU's parameters.

    The paper trained the shape parameters with their own rate (Adam, 1.5e-3 decayed to 3e-5)::

        opt = torch.optim.Adam(agrnu.param_groups(model, lr=3e-3, shape_lr=1.5e-3))

    Extra keyword arguments (e.g. ``weight_decay``) go into the network group only; AGRNU's
    parameters get none.
    """
    shape, other = split_parameters(model)
    groups = [dict(params=other, lr=lr, **kwargs)]
    shape = [p for p in shape if p.requires_grad]
    if shape:
        groups.append(dict(params=shape, lr=shape_lr, weight_decay=0.0))
    return groups


def get_shapes(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """Detached copies of every AGRNU's seven parameters, keyed by module name, for reading the learned shapes."""
    return {name: {k: getattr(m, k).detach().clone() for k in PARAM_NAMES} for name, m in agrnu_modules(model)}

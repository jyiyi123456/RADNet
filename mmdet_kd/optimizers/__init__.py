"""Custom optimizer constructors for GAN-KD workflows."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict

from mmengine.optim import OptimWrapperDict
from mmengine.registry import (
    OPTIM_WRAPPER_CONSTRUCTORS,
    OPTIM_WRAPPERS,
    OPTIMIZERS,
)


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class GANKDOptimWrapperConstructor:
    """Build an OptimWrapperDict for student/discriminator optimizers."""

    def __init__(self, optim_wrapper_cfg: Dict, **kwargs) -> None:
        cfg = optim_wrapper_cfg.copy()
        cfg.pop("type", None)
        cfg.pop("constructor", None)
        for key, value in kwargs.items():
            if isinstance(value, dict):
                cfg[key] = value
        self.student_cfg = cfg.pop("student", None)
        self.discriminator_cfg = cfg.pop("discriminator", None)
        if self.student_cfg is None or self.discriminator_cfg is None:
            raise ValueError(
                "GANKDOptimWrapperConstructor requires both "
                "'student' and 'discriminator' configs."
            )

    def _build_wrapper(self, module, cfg: Dict):
        cfg = cfg.copy()
        optimizer_cfg = cfg.pop("optimizer").copy()
        optimizer_cfg["params"] = [p for p in module.parameters() if p.requires_grad]
        optimizer = OPTIMIZERS.build(optimizer_cfg)
        cfg["optimizer"] = optimizer
        cfg.setdefault("type", "OptimWrapper")
        return OPTIM_WRAPPERS.build(cfg)

    def __call__(self, model) -> OptimWrapperDict:
        wrappers = OrderedDict()
        wrappers["student"] = self._build_wrapper(model.student, self.student_cfg)
        wrappers["discriminator"] = self._build_wrapper(
            model.discriminator, self.discriminator_cfg
        )
        return OptimWrapperDict(**wrappers)


__all__ = ["GANKDOptimWrapperConstructor"]

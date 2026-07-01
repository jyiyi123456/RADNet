"""简单多阶段学习率调节钩子。"""

from __future__ import annotations

from typing import Iterable, List, Optional

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.registry import HOOKS


@HOOKS.register_module()
class GANKDMultiStepLrHook(Hook):
    """为指定优化器实现多阶段学习率衰减。

    参数:
        target: 需要调整的优化器键名（如 'student'）。
        milestones: 触发衰减的 epoch 序列。
        gamma: 每次衰减的倍率。
        base_lr: 记录初始学习率，用于日志。
    """

    priority = "HIGH"

    def __init__(
        self,
        target: str,
        milestones: Iterable[int],
        gamma: float = 0.1,
        base_lr: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.target = target
        self.milestones: List[int] = sorted(int(m) for m in milestones)
        self.gamma = float(gamma)
        self.base_lr = base_lr
        self._applied_steps: set[int] = set()

    @staticmethod
    def _unwrap_model(runner):
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        return model

    def before_train(self, runner) -> None:
        # 记录初始 lr
        wrapper = self._resolve_target_wrapper(runner)
        if wrapper is not None and wrapper.optimizer.param_groups:
            if self.base_lr is None:
                self.base_lr = wrapper.optimizer.param_groups[0]["lr"]

    def before_train_epoch(self, runner) -> None:
        current_epoch = runner.epoch
        if current_epoch not in self.milestones:
            return
        if current_epoch in self._applied_steps:
            return

        wrapper = self._resolve_target_wrapper(runner)
        if wrapper is None:
            return

        optimizer = wrapper.optimizer
        for group in optimizer.param_groups:
            group["lr"] *= self.gamma
        self._applied_steps.add(current_epoch)

        if hasattr(runner, "logger"):
            new_lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else None
            runner.logger.info(
                "[MultiStepLR] Epoch %d reached, multiply %s lr by %.3f => %.5f",
                current_epoch,
                self.target,
                self.gamma,
                new_lr if new_lr is not None else -1.0,
            )

    def _resolve_target_wrapper(self, runner):
        optim_wrapper = getattr(runner, "optim_wrapper", None)
        if optim_wrapper is None:
            return None
        if isinstance(optim_wrapper, dict):
            return optim_wrapper.get(self.target, None)
        if hasattr(optim_wrapper, "optim_wrappers"):
            return optim_wrapper.optim_wrappers.get(self.target, None)
        if hasattr(optim_wrapper, self.target):
            return getattr(optim_wrapper, self.target)
        return None

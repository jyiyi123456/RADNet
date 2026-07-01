"""Hooks for synchronising runner状态到模型。"""

from __future__ import annotations

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.registry import HOOKS


@HOOKS.register_module()
class GANKDEpochSyncHook(Hook):
    """在每个 epoch/iter 开始前将 runner 进度同步到模型和判别器."""

    priority = "HIGH"

    @staticmethod
    def _unwrap_model(runner):
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        return model

    def before_train_epoch(self, runner) -> None:
        model = self._unwrap_model(runner)
        if hasattr(model, "set_train_epoch"):
            model.set_train_epoch(runner.epoch)

    def before_train_iter(self, runner, batch_idx: int, data_batch=None) -> None:
        model = self._unwrap_model(runner)
        if hasattr(model, "set_train_iter"):
            global_iter = runner.iter
            model.set_train_iter(global_iter, batch_idx=batch_idx)

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Set

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class FixedEpochCheckpointHook(Hook):
    """Save a checkpoint at specific epochs without altering the default policy.

    Args:
        epochs (Sequence[int]): Epoch indices (1-based) that should trigger a
            checkpoint save.
        filename_tmpl (str): Template used to name the saved file. Supported
            placeholder ``{epoch}``.
        out_dir (str, optional): Target directory for the checkpoint. Defaults
            to runner.work_dir.
        save_optimizer (bool): Whether to include optimizer states.
        save_param_scheduler (bool): Whether to include scheduler states.
    """

    priority = "LOW"

    def __init__(
        self,
        epochs: Sequence[int],
        filename_tmpl: str = "epoch_{epoch}_stage1.pth",
        out_dir: Optional[str] = None,
        save_optimizer: bool = False,
        save_param_scheduler: bool = False,
    ) -> None:
        if not epochs:
            raise ValueError("`epochs` must contain at least one value.")
        self.epochs: Set[int] = {int(e) for e in epochs}
        self.filename_tmpl = filename_tmpl
        self.out_dir = out_dir
        self.save_optimizer = bool(save_optimizer)
        self.save_param_scheduler = bool(save_param_scheduler)
        self._saved_epochs: Set[int] = set()

    def after_train_epoch(self, runner) -> None:
        current_epoch = runner.epoch + 1  # runner.epoch is 0-based
        if current_epoch not in self.epochs:
            return
        if current_epoch in self._saved_epochs:
            return
        filename = self.filename_tmpl.format(epoch=current_epoch)
        out_dir = self.out_dir or runner.work_dir
        runner.save_checkpoint(
            out_dir=out_dir,
            filename=filename,
            save_optimizer=self.save_optimizer,
            save_param_scheduler=self.save_param_scheduler,
        )
        self._saved_epochs.add(current_epoch)

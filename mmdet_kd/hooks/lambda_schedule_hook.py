from __future__ import annotations

from typing import Optional, Tuple

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.registry import HOOKS


@HOOKS.register_module()
class GANKDLambdaScheduleHook(Hook):
    """Adjust lambda_gan following a staged schedule with optional escalation.

    Stage definitions:
        * stage1_epochs: epochs using lambda_stage1
        * stage2_epochs: epochs using lambda_stage2
        * afterwards: base lambda_stage3, optionally promoted to
          lambda_stage3_high when gan_score stays small.
    """

    priority = "NORMAL"

    def __init__(
        self,
        stage1_epochs: int = 2,
        stage2_epochs: int = 5,
        stage3_warmup_epochs: int = 0,
        lambda_stage1: float = 0.05,
        lambda_stage2: float = 0.10,
        lambda_stage3: float = 0.15,
        lambda_stage3_warmup: float | None = None,
        lambda_stage3_high: float = 0.20,
        score_promote_threshold: float = 0.08,
        score_drop_threshold: float = 0.10,
        promote_patience: int = 200,
        log_interval: Optional[int] = 100,
        drop_patience: int = 50,
        lambda_drop: Optional[float] = None,
        distill_stage1: Optional[float] = None,
        distill_stage2: Optional[float] = None,
        distill_stage3: Optional[float] = None,
        distill_stage3_warmup: Optional[float] = None,
        distill_stage3_high: Optional[float] = None,
        distill_drop: Optional[float] = None,
        head_stage1: Optional[float] = None,
        head_stage2: Optional[float] = None,
        head_stage3_warmup: Optional[float] = None,
        head_stage3: Optional[float] = None,
        head_stage3_high: Optional[float] = None,
        head_drop: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.stage1_epochs = max(int(stage1_epochs), 0)
        self.stage2_epochs = max(int(stage2_epochs), 0)
        self.stage3_warmup_epochs = max(int(stage3_warmup_epochs), 0)
        self.lambda_stage1 = float(lambda_stage1)
        self.lambda_stage2 = float(lambda_stage2)
        self.lambda_stage3 = float(lambda_stage3)
        self.lambda_stage3_warmup = (
            None if lambda_stage3_warmup is None else float(lambda_stage3_warmup)
        )
        self.lambda_stage3_high = float(lambda_stage3_high)
        self.score_promote_threshold = abs(float(score_promote_threshold))
        self.score_drop_threshold = abs(float(score_drop_threshold))
        self.promote_patience = max(int(promote_patience), 1)
        self.log_interval = None if log_interval is None else max(int(log_interval), 1)
        self.drop_patience = max(int(drop_patience), 1)
        self.lambda_drop = float(lambda_drop) if lambda_drop is not None else self.lambda_stage2
        self.distill_stage1 = None if distill_stage1 is None else float(distill_stage1)
        self.distill_stage2 = None if distill_stage2 is None else float(distill_stage2)
        self.distill_stage3 = None if distill_stage3 is None else float(distill_stage3)
        self.distill_stage3_warmup = (
            None if distill_stage3_warmup is None else float(distill_stage3_warmup)
        )
        self.distill_stage3_high = (
            None if distill_stage3_high is None else float(distill_stage3_high)
        )
        self.distill_drop = None if distill_drop is None else float(distill_drop)
        self.head_stage1 = None if head_stage1 is None else float(head_stage1)
        self.head_stage2 = None if head_stage2 is None else float(head_stage2)
        self.head_stage3_warmup = (
            None if head_stage3_warmup is None else float(head_stage3_warmup)
        )
        self.head_stage3 = None if head_stage3 is None else float(head_stage3)
        self.head_stage3_high = (
            None if head_stage3_high is None else float(head_stage3_high)
        )
        self.head_drop = None if head_drop is None else float(head_drop)

        self._low_score_counter = 0
        self._high_score_counter = 0
        self._current_lambda = None
        self._current_distill = None
        self._current_head = None
        self._score_source: Optional[str] = None

    @staticmethod
    def _unwrap_model(runner):
        model = runner.model
        if is_model_wrapper(model):
            model = model.module  # type: ignore[assignment]
        return model

    def before_train_epoch(self, runner) -> None:
        model = self._unwrap_model(runner)
        if not getattr(model, "gan_enabled", True):
            return
        epoch = runner.epoch
        warmup_end = self.stage2_epochs + self.stage3_warmup_epochs
        if epoch < self.stage1_epochs:
            target = self.lambda_stage1
            head_target = self.head_stage1
            distill_target = self.distill_stage1
        elif epoch < self.stage2_epochs:
            target = self.lambda_stage2
            head_target = self.head_stage2
            distill_target = self.distill_stage2
        elif epoch < warmup_end and self.stage3_warmup_epochs > 0:
            target = (
                self.lambda_stage3_warmup
                if self.lambda_stage3_warmup is not None
                else self.lambda_stage3
            )
            distill_target = (
                self.distill_stage3_warmup
                if self.distill_stage3_warmup is not None
                else self.distill_stage3
            )
            head_target = (
                self.head_stage3_warmup
                if self.head_stage3_warmup is not None
                else self.head_stage3
            )
        else:
            target = self.lambda_stage3
            distill_target = self.distill_stage3
            head_target = self.head_stage3
        self._set_lambda(model, runner, target, reason="epoch_schedule", attr="lambda_gan")
        if distill_target is not None:
            self._set_lambda(model, runner, distill_target, reason="epoch_schedule", attr="lambda_distill")
        if head_target is not None:
            self._set_lambda(model, runner, head_target, reason="epoch_schedule", attr="head_distill_weight")
        # reset counter when entering new epoch
        self._low_score_counter = 0
        self._high_score_counter = 0

    def after_train_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        model = self._unwrap_model(runner)
        if not getattr(model, "gan_enabled", True):
            return
        if runner.epoch < self.stage2_epochs:
            return  # only monitor when eligible for promotion

        score_info = self._extract_score(model, runner_iter=runner.iter)
        if score_info is None:
            return
        score_val, source = score_info
        self._score_source = source or self._score_source

        abs_score = abs(score_val)
        if abs_score <= self.score_promote_threshold:
            self._low_score_counter += 1
        else:
            self._low_score_counter = 0

        if score_val >= self.score_drop_threshold:
            self._high_score_counter += 1
        else:
            self._high_score_counter = 0

        target = self.lambda_stage3
        reason = "score_monitor"
        if self._low_score_counter >= self.promote_patience:
            target = self.lambda_stage3_high
            reason = "score_promote"
        elif self._high_score_counter >= self.drop_patience:
            target = self.lambda_drop
            reason = "score_drop"

        self._set_lambda(model, runner, target, reason=reason, attr="lambda_gan")
        distill_target = None
        if self.distill_stage3 is not None:
            distill_target = self.distill_stage3
            if reason == "score_promote" and self.distill_stage3_high is not None:
                distill_target = self.distill_stage3_high
            elif reason == "score_drop" and self.distill_drop is not None:
                distill_target = self.distill_drop
        if distill_target is not None:
            self._set_lambda(model, runner, distill_target, reason=reason, attr="lambda_distill")
        head_target = None
        if self.head_stage3 is not None:
            head_target = self.head_stage3
            if reason == "score_promote" and self.head_stage3_high is not None:
                head_target = self.head_stage3_high
            elif reason == "score_drop" and self.head_drop is not None:
                head_target = self.head_drop
        if head_target is not None:
            self._set_lambda(model, runner, head_target, reason=reason, attr="head_distill_weight")

    def _set_lambda(self, model, runner, value: float, reason: str, attr: str = "lambda_gan") -> None:
        if attr == "lambda_gan":
            current_value = self._current_lambda
        elif attr == "lambda_distill":
            current_value = self._current_distill
        elif attr == "head_distill_weight":
            current_value = self._current_head
        else:
            current_value = getattr(model, attr, None)
        if current_value == value:
            return
        setattr(model, attr, float(value))
        if attr == "lambda_gan":
            self._current_lambda = float(value)
        elif attr == "lambda_distill":
            self._current_distill = float(value)
        elif attr == "head_distill_weight":
            self._current_head = float(value)
        current_iter = getattr(runner, "iter", 0)
        if (
            self.log_interval is not None
            and hasattr(runner, "logger")
            and current_iter % self.log_interval == 0
        ):
            runner.logger.info(
                "[GANKDLambdaSchedule] 设置 %s=%.3f (理由: %s)" % (attr, float(value), reason)
            )

    # ------------------------------------------------------------------
    # Checkpoint persistence
    # ------------------------------------------------------------------
    def before_save_checkpoint(self, runner, checkpoint: dict) -> None:
        state = {
            "current_lambda": self._current_lambda,
            "current_distill": self._current_distill,
            "current_head": self._current_head,
            "low_score_counter": self._low_score_counter,
            "high_score_counter": self._high_score_counter,
            "score_source": self._score_source,
        }
        checkpoint.setdefault("hook_states", {})[self.__class__.__name__] = state

    def after_load_checkpoint(self, runner, checkpoint: dict) -> None:
        state = checkpoint.get("hook_states", {}).get(self.__class__.__name__)
        if not state:
            return
        self._current_lambda = state.get("current_lambda", self._current_lambda)
        self._current_distill = state.get("current_distill", self._current_distill)
        self._current_head = state.get("current_head", self._current_head)
        self._low_score_counter = int(state.get("low_score_counter", 0))
        self._high_score_counter = int(state.get("high_score_counter", 0))
        self._score_source = state.get("score_source", self._score_source)
        if self._current_lambda is not None:
            model = self._unwrap_model(runner)
            model.lambda_gan = float(self._current_lambda)
        if self._current_distill is not None:
            model = self._unwrap_model(runner)
            model.lambda_distill = float(self._current_distill)
        if self._current_head is not None:
            model = self._unwrap_model(runner)
            model.head_distill_weight = float(self._current_head)

    def _extract_score(self, model, runner_iter: int | None = None) -> Tuple[float, Optional[str]] | None:
        """优先使用 score gap，其次回退至 gan_score_fake。"""
        student_logs = getattr(model, "_last_student_logs", None)
        student_iter = getattr(model, "_last_student_iter", None)
        if student_logs is not None and student_iter == runner_iter:
            score_val = student_logs.get("gan_score_fake")
            if score_val is not None:
                try:
                    return float(score_val), "gan_score_fake"
                except (TypeError, ValueError):
                    pass
            score_fake = student_logs.get("score_fake")
            score_real = student_logs.get("score_real")
            if score_fake is not None and score_real is not None:
                try:
                    return float(score_fake) - float(score_real), "score_gap"
                except (TypeError, ValueError):
                    pass
            if score_fake is not None:
                try:
                    return float(score_fake), "score_fake"
                except (TypeError, ValueError):
                    pass
        disc_logs = getattr(model, "_last_disc_logs", None)
        if disc_logs is not None:
            score_fake = disc_logs.get("score_fake")
            score_real = disc_logs.get("score_real")
            if score_fake is not None and score_real is not None:
                try:
                    return float(score_fake) - float(score_real), "score_gap"
                except (TypeError, ValueError):
                    return None
            if score_fake is not None:
                try:
                    return float(score_fake), "score_fake"
                except (TypeError, ValueError):
                    return None
        return None

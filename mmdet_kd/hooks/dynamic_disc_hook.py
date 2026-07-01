"""动态调节判别器强度的钩子。"""

from __future__ import annotations

from typing import Optional, Tuple

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.optim import OptimWrapper
from mmengine.registry import HOOKS


@HOOKS.register_module()
class GANKDDynamicDiscriminatorHook(Hook):
    """根据最近训练信号动态调节判别器学习率与 GAN 权重。

    默认读取 ``gan_score_fake``。当日志中包含 ``score_real`` 与 ``score_fake`` 时，
    会优先使用二者的差值（score_fake - score_real）作为新的指标，从而能够在学生
    得分高于教师时及时提升判别器与 GAN 权重；当学生被压制时则自动衰减，整体策略
    无需额外修改即可适配日志中的真实信号。
    """

    priority = "NORMAL"

    def __init__(
        self,
        adjust_interval: int = 400,
        ema_alpha: float = 0.1,
        score_high: float = 0.1,
        score_low: float = -0.1,
        loss_high: float = 0.8,
        loss_low: float = 0.2,
        lr_step_up: float = 1.2,
        lr_step_down: float = 0.85,
        lr_min: float = 5e-5,
        lr_max: float = 5e-4,
        lambda_step_up: float = 1.05,
        lambda_step_down: float = 0.95,
        lambda_min: float = 0.05,
        lambda_max: float = 0.2,
        status_interval: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.adjust_interval = max(int(adjust_interval), 1)
        self.ema_alpha = float(ema_alpha)
        self.score_high = float(score_high)
        self.score_low = float(score_low)
        self.loss_high = float(loss_high)
        self.loss_low = float(loss_low)
        self.lr_step_up = float(lr_step_up)
        self.lr_step_down = float(lr_step_down)
        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.lambda_step_up = float(lambda_step_up)
        self.lambda_step_down = float(lambda_step_down)
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.status_interval = (
            None if status_interval is None else max(int(status_interval), 1)
        )

        self._ema_score_fake: Optional[float] = None
        self._ema_loss_d: Optional[float] = None
        self._current_lr: Optional[float] = None
        self._current_lambda: Optional[float] = None
        self._iter_counter: int = 0
        self._score_source: Optional[str] = None

    @staticmethod
    def _unwrap_model(runner):
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        return model

    def before_train(self, runner) -> None:
        model = self._unwrap_model(runner)
        self._current_lambda = getattr(model, "lambda_gan", None)
        optim_wrapper = getattr(runner, "optim_wrapper", None)
        discriminator_wrapper = self._extract_wrapper(optim_wrapper)
        if discriminator_wrapper is None:
            return
        optimizer = discriminator_wrapper.optimizer
        if optimizer.param_groups:
            self._current_lr = optimizer.param_groups[0]["lr"]
        else:
            self._current_lr = None

    def _update_ema(self, value: float, attr: str) -> float:
        current = getattr(self, attr)
        if current is None:
            setattr(self, attr, value)
        else:
            updated = (1.0 - self.ema_alpha) * current + self.ema_alpha * value
            setattr(self, attr, updated)
        return getattr(self, attr)

    def after_train_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        model = self._unwrap_model(runner)
        if not getattr(model, "gan_enabled", True):
            return
        last_logs = getattr(model, "_last_logs", None)
        if not last_logs:
            return
        score_value, score_source = self._extract_score(last_logs)
        loss_value = last_logs.get("loss_d", None)
        if score_value is None or loss_value is None:
            return
        try:
            score_fake = float(score_value)
            loss_d = float(loss_value)
        except Exception:  # noqa: BLE001
            return

        ema_score = self._update_ema(score_fake, "_ema_score_fake")
        ema_loss = self._update_ema(loss_d, "_ema_loss_d")
        self._iter_counter += 1
        if score_source is not None:
            self._score_source = score_source

        if self._iter_counter % self.adjust_interval != 0:
            return
        if self._current_lr is None or self._current_lambda is None:
            return

        discriminator_wrapper = self._extract_wrapper(runner.optim_wrapper)
        if discriminator_wrapper is None:
            return
        optimizer = discriminator_wrapper.optimizer
        model_lambda = getattr(model, "lambda_gan", self._current_lambda)

        message = None
        if ema_score > self.score_high or ema_loss > self.loss_high:
            new_lr = min(self._current_lr * self.lr_step_up, self.lr_max)
            new_lambda = min(model_lambda * self.lambda_step_up, self.lambda_max)
            if new_lr > self._current_lr * 1.0001 or new_lambda > model_lambda * 1.0001:
                for group in optimizer.param_groups:
                    group["lr"] = new_lr
                setattr(model, "lambda_gan", new_lambda)
                self._current_lr = new_lr
                self._current_lambda = new_lambda
                message = (
                    f"[DynamicDisc] 判别器偏弱，提升 lr -> {new_lr:.2e}, lambda_gan -> {new_lambda:.3f} "
                    f"(EMA score={ema_score:.3f}, loss_d={ema_loss:.3f}, source={self._score_source})"
                )
        elif ema_score < self.score_low and ema_loss < self.loss_low:
            new_lr = max(self._current_lr * self.lr_step_down, self.lr_min)
            new_lambda = max(model_lambda * self.lambda_step_down, self.lambda_min)
            if new_lr < self._current_lr * 0.9999 or new_lambda < model_lambda * 0.9999:
                for group in optimizer.param_groups:
                    group["lr"] = new_lr
                setattr(model, "lambda_gan", new_lambda)
                self._current_lr = new_lr
                self._current_lambda = new_lambda
                message = (
                    f"[DynamicDisc] 判别器偏强，降低 lr -> {new_lr:.2e}, lambda_gan -> {new_lambda:.3f} "
                    f"(EMA score={ema_score:.3f}, loss_d={ema_loss:.3f}, source={self._score_source})"
                )

        if message is not None and hasattr(runner, "logger"):
            runner.logger.info(message)
        elif (
            message is None
            and self.status_interval is not None
            and self._iter_counter % self.status_interval == 0
            and hasattr(runner, "logger")
        ):
            runner.logger.info(
                "[DynamicDisc][monitor] lr=%.2e lambda_gan=%.3f "
                "(EMA score=%.3f, loss_d=%.3f, source=%s)"
                % (
                    self._current_lr,
                    getattr(model, "lambda_gan", self._current_lambda),
                    ema_score,
                    ema_loss,
                    self._score_source,
                )
            )

    @staticmethod
    def _extract_wrapper(optim_wrapper) -> Optional[OptimWrapper]:
        if optim_wrapper is None:
            return None
        if isinstance(optim_wrapper, dict):
            return optim_wrapper.get("discriminator", None)
        if hasattr(optim_wrapper, "optim_wrappers"):
            return optim_wrapper.optim_wrappers.get("discriminator", None)
        if hasattr(optim_wrapper, "discriminator"):
            return getattr(optim_wrapper, "discriminator")
        return None

    def _extract_score(self, log_vars: dict) -> Tuple[Optional[float], Optional[str]]:
        """尝试解析日志中的得分指标。"""
        if not log_vars:
            return None, None
        score_fake = log_vars.get("score_fake")
        score_real = log_vars.get("score_real")
        if score_fake is not None and score_real is not None:
            try:
                return float(score_fake) - float(score_real), "score_gap"
            except (TypeError, ValueError):  # noqa: BLE001
                return None, None
        if score_fake is not None:
            try:
                return float(score_fake), "score_fake"
            except (TypeError, ValueError):  # noqa: BLE001
                return None, None
        raw = log_vars.get("gan_score_fake")
        if raw is not None:
            try:
                return float(raw), "gan_score_fake"
            except (TypeError, ValueError):  # noqa: BLE001
                return None, None
        return None, None

    # ------------------------------------------------------------------
    # Checkpoint persistence
    # ------------------------------------------------------------------
    def before_save_checkpoint(self, runner, checkpoint: dict) -> None:
        state = {
            "ema_score": self._ema_score_fake,
            "ema_loss": self._ema_loss_d,
            "current_lr": self._current_lr,
            "current_lambda": self._current_lambda,
            "iter_counter": self._iter_counter,
            "score_source": self._score_source,
        }
        checkpoint.setdefault("hook_states", {})[self.__class__.__name__] = state

    def after_load_checkpoint(self, runner, checkpoint: dict) -> None:
        state = checkpoint.get("hook_states", {}).get(self.__class__.__name__)
        if not state:
            return
        self._ema_score_fake = state.get("ema_score")
        self._ema_loss_d = state.get("ema_loss")
        self._current_lr = state.get("current_lr")
        self._current_lambda = state.get("current_lambda")
        self._iter_counter = int(state.get("iter_counter", 0))
        self._score_source = state.get("score_source", self._score_source)

        model = self._unwrap_model(runner)
        if self._current_lambda is not None:
            setattr(model, "lambda_gan", float(self._current_lambda))

        discriminator_wrapper = self._extract_wrapper(runner.optim_wrapper)
        if discriminator_wrapper is not None and self._current_lr is not None:
            optimizer = discriminator_wrapper.optimizer
            for group in optimizer.param_groups:
                group["lr"] = float(self._current_lr)

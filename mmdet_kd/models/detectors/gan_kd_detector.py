from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Sequence, Tuple

import torch
from mmengine.optim import OptimWrapper, OptimWrapperDict

from mmdet.registry import MODELS
from mmdet.structures.det_data_sample import DetDataSample

from .base_kd_detector import BaseKDDetector


def _ensure_scalar(value: torch.Tensor | float, device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        return torch.tensor(float(value), device=device)
    value = value.detach()
    if value.numel() != 1:
        value = value.mean()
    return value.to(device)


@MODELS.register_module()
class GANKDDetector(BaseKDDetector):

    def __init__(
        self,
        student: dict,
        teacher: dict,
        discriminator: dict,
        gan_loss: dict,
        distill_loss: dict,
        head_distill_loss: dict | None = None,
        data_preprocessor: dict | None = None,
        init_cfg: dict | None = None,
        kd_cfg: dict | None = None,
    ) -> None:
        super().__init__(
            student=student,
            teacher=teacher,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
            kd_cfg=kd_cfg,
        )

        self.discriminator = MODELS.build(discriminator)
        self.gan_loss = MODELS.build(gan_loss)
        self.distill_loss = MODELS.build(distill_loss)
        self.head_distill_loss = MODELS.build(head_distill_loss) if head_distill_loss else None

        self.lambda_gan = self.kd_cfg.get("lambda_gan", 0.5)
        self.lambda_distill = self.kd_cfg.get("lambda_distill", 0.5)
        self.head_distill_weight = self.kd_cfg.get("head_distill_weight", 1.0)
        self.separate_head_distill_scaling = bool(
            self.kd_cfg.get("separate_head_distill_scaling", False)
        )
        self.d_steps = self.kd_cfg.get("d_steps", 1)
        self.g_steps = self.kd_cfg.get("g_steps", 1)
        feature_align_cfg = self.kd_cfg.get("feature_align")
        self.feature_align = MODELS.build(feature_align_cfg) if feature_align_cfg else None
        disc_levels = getattr(self.discriminator, "selected_levels", None)
        if disc_levels is None:
            disc_levels = tuple(range(getattr(self.discriminator, "num_levels", 5)))
        else:
            disc_levels = tuple(disc_levels)
        requested_levels = self.kd_cfg.get("gan_levels")
        if requested_levels is not None:
            mapped_levels = []
            for level in sorted(requested_levels):
                if level in disc_levels:
                    mapped_levels.append(disc_levels.index(level))
                elif 0 <= level < len(disc_levels) and disc_levels[level] == level:
                    mapped_levels.append(level)
                else:
                    raise ValueError(
                        f"GAN level index {level} is not available in discriminator levels {disc_levels}."
                    )
        else:
            mapped_levels = list(range(len(disc_levels)))
        self.gan_levels = mapped_levels
        self.gan_level_labels = [disc_levels[idx] for idx in self.gan_levels]
        self.gan_warmup_epochs = self.kd_cfg.get("gan_warmup_epochs", 0)

        self.gan_enabled = True
        self.distill_enabled = self.lambda_distill > 0
        self._last_teacher_cls_maps = None
        self._last_anchor_weight_maps = None

        self._current_epoch = 0
        self._current_iter = 0

        self._train_cycle = max(self.d_steps + max(self.g_steps, 1), 1)
        self._train_phase_step = 0

        self._last_disc_logs: OrderedDict | None = None
        self._last_disc_iter: int | None = None
        self._last_student_logs: OrderedDict | None = None
        self._last_student_iter: int | None = None
        self._teacher_input_transform_logged = False

    def _should_transform_teacher_inputs(self) -> bool:
        teacher_dp = getattr(self.teacher, "data_preprocessor", None)
        teacher_bgr_to_rgb = getattr(teacher_dp, "bgr_to_rgb", None)
        teacher_backbone = getattr(self.teacher, "backbone", None)
        teacher_style = getattr(teacher_backbone, "style", None)
        if teacher_bgr_to_rgb is False:
            return True
        return teacher_style is not None and str(teacher_style).lower() == "caffe"

    @staticmethod
    def _to_stats_tensor(
        values: Sequence[float] | torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
        fallback: Sequence[float],
    ) -> torch.Tensor:
        if values is None:
            tensor = torch.tensor(fallback, device=device, dtype=dtype)
        elif isinstance(values, torch.Tensor):
            tensor = values.to(device=device, dtype=dtype)
        else:
            tensor = torch.tensor(list(values), device=device, dtype=dtype)
        return tensor.view(1, -1, 1, 1)

    def _transform_teacher_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        dp = self.data_preprocessor
        mean_root = self._to_stats_tensor(
            getattr(dp, "mean", None),
            device=inputs.device,
            dtype=inputs.dtype,
            fallback=(0.0, 0.0, 0.0),
        )
        std_root = self._to_stats_tensor(
            getattr(dp, "std", None),
            device=inputs.device,
            dtype=inputs.dtype,
            fallback=(1.0, 1.0, 1.0),
        )
        rgb = inputs * std_root + mean_root
        bgr = rgb[:, [2, 1, 0], :, :]
        mean_teacher = self._to_stats_tensor(
            (102.9801, 115.9465, 122.7717),
            device=inputs.device,
            dtype=inputs.dtype,
            fallback=(0.0, 0.0, 0.0),
        )
        std_teacher = self._to_stats_tensor(
            (1.0, 1.0, 1.0),
            device=inputs.device,
            dtype=inputs.dtype,
            fallback=(1.0, 1.0, 1.0),
        )
        return (bgr - mean_teacher) / std_teacher

    def forward_train(
        self, inputs: torch.Tensor, data_samples: Sequence[DetDataSample], **kwargs
    ) -> Dict[str, torch.Tensor]:
        return self.loss(inputs, data_samples, **kwargs)

    def _prepare_features(self, inputs: torch.Tensor):
        student_feats = self.extract_student_feats(inputs)
        if self.feature_align is not None:
            student_feats = self.feature_align(student_feats)
        teacher_inputs = inputs
        transform_enabled = self._should_transform_teacher_inputs()
        if transform_enabled:
            teacher_inputs = self._transform_teacher_inputs(inputs)
        if not self._teacher_input_transform_logged:
            logger = getattr(self, "logger", None)
            message = f"teacher_input_transform enabled: {transform_enabled}"
            if logger is not None:
                logger.info(message)
            else:
                print(message)
            self._teacher_input_transform_logged = True
        with torch.no_grad():
            teacher_feats = self.extract_teacher_feats(teacher_inputs)
            if self.feature_align is not None:
                teacher_feats = self.feature_align(teacher_feats)
        return student_feats, teacher_feats

    @staticmethod
    def _convert_branch(
        branch, detach: bool = False
    ) -> Tuple[torch.Tensor, ...] | Tuple[()] | None:
        if branch is None:
            return None
        if not isinstance(branch, (list, tuple)):
            branch = (branch,)
        if detach:
            return tuple(t.detach() for t in branch)
        return tuple(branch)

    def _gather_head_outputs(
        self,
        head,
        feats: Sequence[torch.Tensor],
        detach: bool = False,
    ) -> Dict[str, Tuple[torch.Tensor, ...]] | None:
        if head is None:
            return None
        outputs = head(feats)
        if not isinstance(outputs, (list, tuple)):
            outputs = (outputs,)
        outputs = list(outputs)
        head_name = type(head).__name__.lower()
        bundle: Dict[str, Tuple[torch.Tensor, ...] | None] = {
            "cls": self._convert_branch(outputs[0] if outputs else None, detach=detach),
            "bbox": self._convert_branch(outputs[1] if len(outputs) > 1 else None, detach=detach),
            "centerness": None,
            "objectness": None,
        }
        if len(outputs) > 2:
            aux = self._convert_branch(outputs[2], detach=detach)
            if "yolo" in head_name:
                bundle["objectness"] = aux
            else:
                bundle["centerness"] = aux
        return bundle

    def _select_scores(self, scores):
        return [scores[i] for i in self.gan_levels]

    def set_train_epoch(self, epoch: int) -> None:
        self._current_epoch = max(int(epoch), 0)

    def set_train_iter(self, iteration: int, batch_idx: int | None = None) -> None:
        self._current_iter = max(int(iteration), 0)

    def _train_discriminator(
        self,
        data: Dict,
        optim_wrapper: OptimWrapper,
    ) -> OrderedDict:
        data = self.data_preprocessor(data, training=True)
        inputs = data["inputs"]
        data_samples = data["data_samples"]

        student_feats, teacher_feats = self._prepare_features(inputs)
        student_detached = tuple(feat.detach() for feat in student_feats)

        real_scores_all = self.discriminator(teacher_feats)
        fake_scores_all = self.discriminator(student_detached)
        real_scores = self._select_scores(real_scores_all)
        fake_scores = self._select_scores(fake_scores_all)
        d_losses = self.gan_loss.discriminator_loss(real_scores, fake_scores)

        loss_dict = {k: v for k, v in d_losses.items() if "loss" in k}
        metrics = {k: v for k, v in d_losses.items() if "loss" not in k}
        loss, log_vars = self.parse_losses(loss_dict)

        device = loss.device
        log_vars = OrderedDict(log_vars)
        for name, value in metrics.items():
            log_vars[name] = _ensure_scalar(value, device)
        optim_wrapper.update_params(loss)

        log_vars["phase"] = _ensure_scalar(0.0, device)
        primary = OrderedDict((k, _ensure_scalar(v, device)) for k, v in log_vars.items())
        primary["lambda_gan"] = _ensure_scalar(getattr(self, "lambda_gan", 0.0), device)
        num_samples = loss.new_tensor(float(len(data_samples)))
        record = OrderedDict(loss=loss, log_vars=primary, num_samples=num_samples)
        self._last_disc_logs = primary
        self._last_disc_iter = getattr(self, "_current_iter", None)
        return record

    def _train_student(
        self,
        data: Dict,
        student_optim: OptimWrapper,
    ) -> OrderedDict:
        data = self.data_preprocessor(data, training=True)
        inputs = data["inputs"]
        data_samples = data["data_samples"]

        student_feats, teacher_feats = self._prepare_features(inputs)
        self._last_anchor_weight_maps = None
        student_head = getattr(self.student, "bbox_head", None)
        teacher_head = getattr(self.teacher, "bbox_head", None)
        student_head_outputs = self._gather_head_outputs(student_head, student_feats, detach=False)
        teacher_head_outputs = None
        if teacher_head is not None:
            with torch.no_grad():
                teacher_head_outputs = self._gather_head_outputs(teacher_head, teacher_feats, detach=True)

        teacher_cls_maps = None
        if teacher_head_outputs is not None and teacher_head_outputs.get("cls"):
            teacher_cls_maps = tuple(
                torch.sigmoid(score).amax(dim=1, keepdim=True) for score in teacher_head_outputs["cls"]
            )
        self._last_teacher_cls_maps = tuple(t.detach() for t in teacher_cls_maps) if teacher_cls_maps else None

        det_losses = self.student.loss(inputs, data_samples)
        gan_losses = {}
        distill_losses = {}
        head_distill_losses = {}
        fake_scores = None
        if self.gan_enabled and self.lambda_gan > 0:
            fake_scores_all = self.discriminator(student_feats)
            fake_scores = self._select_scores(fake_scores_all)
            gan_losses = self.gan_loss.generator_loss(fake_scores)
        if self.distill_enabled and self.lambda_distill > 0:
            distill_losses = self.distill_loss(
                student_feats=student_feats,
                teacher_feats=teacher_feats,
                data_samples=data_samples,
                teacher_conf_maps=teacher_cls_maps,
            )
            weight_maps = getattr(self.distill_loss, "_last_weight_maps", None)
            if weight_maps is not None:
                self._last_anchor_weight_maps = tuple(w.detach() for w in weight_maps)
        if self.head_distill_loss is not None and student_head_outputs and teacher_head_outputs:
            head_losses = self.head_distill_loss(
                student_outputs=student_head_outputs,
                teacher_outputs=teacher_head_outputs,
            )
            for name, value in head_losses.items():
                if self.separate_head_distill_scaling:
                    head_distill_losses[f"head_{name}"] = value
                else:
                    distill_losses[f"head_{name}"] = value * float(self.head_distill_weight)

        total_losses = dict(det_losses)
        warmup_factor = 1.0
        if self.gan_warmup_epochs:
            current_epoch = getattr(self, "_current_epoch", None)
            if current_epoch is None:
                current_epoch = getattr(self, "epoch", 0)
            warmup_factor = min(1.0, max(0.0, (current_epoch + 1) / max(self.gan_warmup_epochs, 1)))
        if self.lambda_gan > 0:
            for name, value in gan_losses.items():
                total_losses[f"gan_{name}"] = value * self.lambda_gan * warmup_factor
        if self.lambda_distill > 0:
            for name, value in distill_losses.items():
                total_losses[f"distill_{name}"] = value * self.lambda_distill
        if self.separate_head_distill_scaling and self.head_distill_weight > 0:
            for name, value in head_distill_losses.items():
                total_losses[f"distill_{name}"] = value * self.head_distill_weight

        loss_dict = {k: v for k, v in total_losses.items() if "loss" in k}
        metrics = {k: v for k, v in total_losses.items() if "loss" not in k}
        loss, log_vars = self.parse_losses(loss_dict)

        device = loss.device
        log_vars = OrderedDict(log_vars)
        for name, value in metrics.items():
            log_vars[name] = _ensure_scalar(value, device)
        student_optim.update_params(loss)

        log_vars["phase"] = _ensure_scalar(1.0, device)
        log_vars["gan_warmup"] = _ensure_scalar(warmup_factor, device)
        primary = OrderedDict((k, _ensure_scalar(v, device)) for k, v in log_vars.items())
        primary["lambda_gan"] = _ensure_scalar(getattr(self, "lambda_gan", 0.0), device)
        num_samples = loss.new_tensor(float(len(data_samples)))
        record = OrderedDict(loss=loss, log_vars=primary, num_samples=num_samples)
        self._last_student_logs = primary
        self._last_student_iter = getattr(self, "_current_iter", None)
        return record

    def train_step(
        self,
        data: Dict,
        optim_wrapper: OptimWrapper | OptimWrapperDict,
    ) -> OrderedDict:
        if isinstance(optim_wrapper, OptimWrapperDict):
            student_optim = optim_wrapper.optim_wrappers.get("student")
            discriminator_optim = optim_wrapper.optim_wrappers.get("discriminator")
        elif isinstance(optim_wrapper, dict):
            student_optim = optim_wrapper.get("student")
            discriminator_optim = optim_wrapper.get("discriminator")
        elif isinstance(optim_wrapper, OptimWrapper):
            student_optim = optim_wrapper
            discriminator_optim = None
        else:
            raise TypeError("Unsupported optim_wrapper type received.")

        gan_active = (
            self.gan_enabled
            and self.lambda_gan > 0
            and self.g_steps > 0
            and discriminator_optim is not None
        )
        distill_active = (
            (self.distill_enabled and self.lambda_distill > 0)
            or (self.head_distill_loss is not None and self.head_distill_weight > 0)
        )

        if not gan_active:
            if student_optim is None:
                raise KeyError("Student optimizer is required when GAN training is disabled.")
            if distill_active:
                # Keep KD losses active even when adversarial branch is disabled.
                outputs = self._train_student(data, student_optim)
            else:
                outputs = self._standard_train_step(data, student_optim)
        else:
            cycle_length = max(self.d_steps + max(self.g_steps, 1), 1)
            self._train_cycle = cycle_length
            cycle_pos = self._train_phase_step % cycle_length
            if self.d_steps > 0 and cycle_pos < self.d_steps:
                outputs = self._train_discriminator(data, discriminator_optim)
            else:
                if student_optim is None:
                    raise KeyError("Student optimizer missing in OptimWrapperDict.")
                outputs = self._train_student(data, student_optim)
            self._train_phase_step += 1

        outputs = self._normalize_outputs(outputs)
        self._last_logs = outputs
        return self._flatten_runner_outputs(outputs)

    @staticmethod
    def _normalize_outputs(outputs: OrderedDict) -> OrderedDict:
        """Ensure losses/metrics conform to 1-dim tensors for logging."""
        loss = outputs.get("loss", None)
        if loss is None:
            return outputs
        device = loss.device if hasattr(loss, "device") else torch.device("cpu")

        log_vars = outputs.get("log_vars")
        if log_vars:
            for name, value in list(log_vars.items()):
                if not hasattr(value, "numel") or value.numel() != 1:
                    log_vars[name] = _ensure_scalar(value, device)
                else:
                    log_vars[name] = value.detach().to(device)

        num_samples = outputs.get("num_samples")
        if num_samples is not None:
            if not hasattr(num_samples, "numel") or num_samples.numel() != 1:
                outputs["num_samples"] = _ensure_scalar(num_samples, device)
            else:
                outputs["num_samples"] = num_samples.detach().to(device)

        if not hasattr(loss, "numel") or loss.numel() != 1:
            outputs["loss"] = _ensure_scalar(loss, device)
        else:
            outputs["loss"] = loss.detach().to(device)

        return outputs

    @staticmethod
    def _flatten_runner_outputs(outputs: OrderedDict) -> OrderedDict:
        """Flatten nested outputs into scalars expected by the runner."""
        flat = OrderedDict()
        log_vars = outputs.get("log_vars", {})
        for name, value in log_vars.items():
            if hasattr(value, "detach"):
                flat[name] = value.detach()
            else:
                flat[name] = value

        if "loss" in outputs:
            flat.setdefault("loss", outputs["loss"].detach() if hasattr(outputs["loss"], "detach") else outputs["loss"])

        return flat

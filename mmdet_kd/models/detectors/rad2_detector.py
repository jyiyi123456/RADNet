"""RAD_2 detector with one discriminator and one student update per batch."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict

import torch
from mmengine.optim import OptimWrapper, OptimWrapperDict

from mmdet.registry import MODELS

from .gan_kd_detector import GANKDDetector, _ensure_scalar


@MODELS.register_module()
class RAD2Detector(GANKDDetector):
    """Train discriminator first and student second on every input batch.

    The original :class:`GANKDDetector` alternates discriminator/student
    batches.  This subclass deliberately leaves that implementation untouched
    and provides the paired-update schedule required by the RAD_2 experiment.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._rad2_discriminator_updates = 0
        self._rad2_student_updates = 0

    @staticmethod
    def _get_optimizers(
        optim_wrapper: OptimWrapper | OptimWrapperDict | dict,
    ) -> tuple[OptimWrapper, OptimWrapper]:
        if isinstance(optim_wrapper, OptimWrapperDict):
            wrappers = optim_wrapper.optim_wrappers
            student_optim = wrappers.get("student")
            discriminator_optim = wrappers.get("discriminator")
        elif isinstance(optim_wrapper, dict):
            student_optim = optim_wrapper.get("student")
            discriminator_optim = optim_wrapper.get("discriminator")
        else:
            raise TypeError(
                "RAD2Detector requires an OptimWrapperDict containing "
                "'student' and 'discriminator' optimizers."
            )

        if student_optim is None:
            raise KeyError("RAD_2 requires the student optimizer.")
        if discriminator_optim is None:
            raise KeyError("RAD_2 requires the discriminator optimizer.")
        return student_optim, discriminator_optim

    def _train_student_with_frozen_discriminator(
        self,
        data: Dict,
        student_optim: OptimWrapper,
    ) -> OrderedDict:
        parameters = list(self.discriminator.parameters())
        original_requires_grad = [param.requires_grad for param in parameters]
        try:
            for param in parameters:
                param.requires_grad_(False)
            return self._train_student(data, student_optim)
        finally:
            for param, requires_grad in zip(parameters, original_requires_grad):
                param.requires_grad_(requires_grad)

    def train_step(
        self,
        data: Dict,
        optim_wrapper: OptimWrapper | OptimWrapperDict,
    ) -> OrderedDict:
        student_optim, discriminator_optim = self._get_optimizers(optim_wrapper)

        # Clear any stale discriminator gradients before its dedicated update.
        discriminator_optim.zero_grad()
        discriminator_outputs = self._train_discriminator(data, discriminator_optim)
        self._rad2_discriminator_updates += 1

        # Reuse the same already-loaded batch.  Freezing discriminator
        # parameters still permits gradients to flow through it to the student.
        student_outputs = self._train_student_with_frozen_discriminator(
            data, student_optim
        )
        self._rad2_student_updates += 1

        discriminator_outputs = self._normalize_outputs(discriminator_outputs)
        student_outputs = self._normalize_outputs(student_outputs)
        outputs = self._flatten_runner_outputs(student_outputs)

        device = student_outputs["loss"].device
        for name, value in discriminator_outputs.get("log_vars", {}).items():
            outputs[f"disc_{name}"] = _ensure_scalar(value, device)
        outputs["rad2_discriminator_updates_per_batch"] = _ensure_scalar(1.0, device)
        outputs["rad2_student_updates_per_batch"] = _ensure_scalar(1.0, device)

        self._last_logs = OrderedDict(
            discriminator=discriminator_outputs,
            student=student_outputs,
        )
        return outputs

"""MMDetection 3.x detector wrapper for FGD."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from mmengine.model import BaseModel

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

from .base_kd_detector import BaseKDDetector


@MODELS.register_module()
class FGDDetector(BaseKDDetector):
    def __init__(self, fgd_loss: dict, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fgd_loss = MODELS.build(fgd_loss)

    def loss(
        self,
        inputs: torch.Tensor,
        data_samples: Sequence[DetDataSample],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        student_feats = self.student.extract_feat(inputs)
        with torch.no_grad():
            teacher_feats = self.teacher.extract_feat(inputs)
        losses = self.student.bbox_head.loss(student_feats, data_samples)
        losses.update(self.fgd_loss(student_feats, teacher_feats, data_samples))
        return losses

    def train_step(self, data, optim_wrapper):
        # BaseKDDetector keeps a legacy nested return structure for RAD's
        # custom loop. FGD uses MMEngine's standard flat logging contract.
        return BaseModel.train_step(self, data, optim_wrapper)

"""Plain feature distillation loss without spatial weighting."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from mmdet.registry import MODELS
from mmdet.structures.det_data_sample import DetDataSample


@MODELS.register_module()
class FeatureDistillLoss(nn.Module):
    """Compute unweighted L2 distance between teacher/student feature maps."""

    def __init__(self, reduction: str = "mean", eps: float = 1e-6) -> None:
        super().__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
        data_samples: Sequence[DetDataSample],
        teacher_conf_maps: Optional[Sequence[torch.Tensor]] = None,
    ) -> dict:
        del data_samples, teacher_conf_maps
        if len(student_feats) != len(teacher_feats):
            raise ValueError("student_feats and teacher_feats must share the same number of levels.")

        total = student_feats[0].new_tensor(0.0)
        count = student_feats[0].new_tensor(0.0)
        for level, (s_feat, t_feat) in enumerate(zip(student_feats, teacher_feats)):
            if s_feat.shape != t_feat.shape:
                raise ValueError(f"Feature shapes differ at level {level}: {s_feat.shape} vs {t_feat.shape}")
            diff = (s_feat - t_feat) ** 2
            total = total + diff.sum()
            count = count + diff.new_tensor(float(diff.numel()))

        if self.reduction == "mean":
            loss = total / count.clamp_min(self.eps)
        elif self.reduction == "sum":
            loss = total
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")

        return dict(loss_distill=loss, distill_weight_sum=count.detach())

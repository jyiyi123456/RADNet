"""Pearson Knowledge Distillation feature loss.

Adapted from the official OpenMMLab PKD implementation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS


def _normalize(feature: torch.Tensor) -> torch.Tensor:
    n, c, h, w = feature.shape
    channel_first = feature.permute(1, 0, 2, 3).reshape(c, -1)
    mean = channel_first.mean(dim=-1, keepdim=True)
    std = channel_first.std(dim=-1, keepdim=True)
    normalized = (channel_first - mean) / (std + 1e-6)
    return normalized.reshape(c, n, h, w).permute(1, 0, 2, 3)


@MODELS.register_module()
class PKDFeatureLoss(nn.Module):
    """Apply normalized Pearson feature matching to each FPN level."""

    def __init__(
        self,
        loss_weight: float = 10.0,
        num_levels: int = 4,
    ) -> None:
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.num_levels = int(num_levels)
        if self.num_levels <= 0:
            raise ValueError("num_levels must be positive.")

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
    ):
        if len(student_feats) != len(teacher_feats):
            raise ValueError("PKD requires matching student/teacher FPN levels.")
        if len(student_feats) < self.num_levels:
            raise ValueError(
                f"PKD requested {self.num_levels} FPN levels, but only "
                f"{len(student_feats)} are available."
            )
        return {
            f"loss_pkd_p{level + 3}": (
                F.mse_loss(
                    _normalize(student),
                    _normalize(teacher.detach()),
                    reduction="mean",
                )
                * 0.5
                * self.loss_weight
            )
            for level, (student, teacher) in enumerate(
                zip(
                    student_feats[: self.num_levels],
                    teacher_feats[: self.num_levels],
                )
            )
        }

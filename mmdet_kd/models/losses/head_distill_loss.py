"""Prediction Consistency Module for RetinaNet heads."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS


def _reshape_cls(score: torch.Tensor, num_classes: int) -> torch.Tensor:
    batch, channels, height, width = score.shape
    if channels % num_classes != 0:
        raise ValueError(
            f"Classification channels ({channels}) are not divisible by "
            f"num_classes ({num_classes})."
        )
    anchors = channels // num_classes
    return (
        score.view(batch, anchors, num_classes, height, width)
        .permute(0, 1, 3, 4, 2)
        .reshape(batch, -1, num_classes)
    )


def _reshape_bbox(pred: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = pred.shape
    if channels % 4 != 0:
        raise ValueError(f"Bounding-box channels ({channels}) are not divisible by 4.")
    anchors = channels // 4
    return (
        pred.view(batch, anchors, 4, height, width)
        .permute(0, 1, 3, 4, 2)
        .reshape(batch, -1, 4)
    )


@MODELS.register_module()
class RetinaHeadDistillLoss(nn.Module):
    """Distill RetinaNet classification logits and box-regression outputs."""

    def __init__(
        self,
        num_classes: int,
        cls_weight: float = 1.0,
        bbox_weight: float = 1.0,
        temperature: float = 2.0,
        smooth_l1_beta: float = 1.0 / 9,
        strides: Sequence[int] = (8, 16, 32, 64, 128),
        cls_level_weights: Sequence[float] | None = None,
        bbox_level_weights: Sequence[float] | None = None,
        reduction: str = "mean",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.cls_weight = float(cls_weight)
        self.bbox_weight = float(bbox_weight)
        self.temperature = float(temperature)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.strides = tuple(strides)
        self.reduction = reduction
        self.eps = float(eps)
        levels = len(self.strides)
        self.cls_level_weights = tuple(cls_level_weights or [1.0] * levels)
        self.bbox_level_weights = tuple(bbox_level_weights or [1.0] * levels)
        if len(self.cls_level_weights) != levels:
            raise ValueError("cls_level_weights must match the number of FPN levels.")
        if len(self.bbox_level_weights) != levels:
            raise ValueError("bbox_level_weights must match the number of FPN levels.")

    def forward(
        self,
        student_outputs: Dict[str, Sequence[torch.Tensor]],
        teacher_outputs: Dict[str, Sequence[torch.Tensor]],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        student_cls = student_outputs.get("cls", ())
        teacher_cls = teacher_outputs.get("cls", ())
        student_bbox = student_outputs.get("bbox", ())
        teacher_bbox = teacher_outputs.get("bbox", ())
        if len(student_cls) != len(teacher_cls) or len(student_bbox) != len(teacher_bbox):
            raise ValueError("Teacher and student head outputs must have matching FPN levels.")

        losses: Dict[str, torch.Tensor] = {}
        if self.cls_weight > 0:
            temperature = self.temperature
            cls_losses = []
            total_weight = 0.0
            for student, teacher, weight in zip(
                student_cls, teacher_cls, self.cls_level_weights
            ):
                student_logits = _reshape_cls(student, self.num_classes)
                teacher_logits = _reshape_cls(teacher.detach(), self.num_classes)
                teacher_prob = torch.sigmoid(teacher_logits / temperature).clamp_(
                    self.eps, 1.0 - self.eps
                )
                cls_loss = F.binary_cross_entropy_with_logits(
                    student_logits / temperature,
                    teacher_prob,
                    reduction=self.reduction,
                ) * (temperature * temperature)
                cls_losses.append(cls_loss * weight)
                total_weight += weight
            if cls_losses:
                losses["cls"] = (
                    sum(cls_losses) / max(total_weight, self.eps) * self.cls_weight
                )

        if self.bbox_weight > 0:
            bbox_losses = []
            total_weight = 0.0
            for student, teacher, weight in zip(
                student_bbox, teacher_bbox, self.bbox_level_weights
            ):
                bbox_loss = F.smooth_l1_loss(
                    _reshape_bbox(student),
                    _reshape_bbox(teacher.detach()),
                    beta=self.smooth_l1_beta,
                    reduction=self.reduction,
                )
                bbox_losses.append(bbox_loss * weight)
                total_weight += weight
            if bbox_losses:
                losses["bbox"] = (
                    sum(bbox_losses) / max(total_weight, self.eps) * self.bbox_weight
                )

        return losses

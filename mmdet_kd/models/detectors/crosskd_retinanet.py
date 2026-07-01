"""Cross-head Knowledge Distillation for RetinaNet.

Adapted to the local MMDetection 3.1 project from the official CrossKD code:
https://github.com/jbwang1997/CrossKD
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet.models.detectors import SingleStageDetector
from mmdet.models.utils import images_to_levels, multi_apply, unpack_gt_instances
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.structures.bbox import cat_boxes
from mmengine.runner.checkpoint import load_checkpoint


def _weight_reduce_loss(loss, weight=None, avg_factor=None):
    if weight is not None:
        loss = loss * weight
    if avg_factor is None:
        return loss.mean()
    return loss.sum() / max(float(avg_factor), 1.0)


@MODELS.register_module()
class CrossKDRetinaNet(SingleStageDetector):
    """Official CrossKD formulation specialized for RetinaNet."""

    def __init__(
        self,
        teacher: dict,
        teacher_checkpoint: str,
        reused_teacher_head_idx: int = 3,
        cls_kd_weight: float = 1.0,
        reg_kd_weight: float = 1.0,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        teacher_model = MODELS.build(teacher)
        load_checkpoint(
            teacher_model,
            teacher_checkpoint,
            map_location="cpu",
            strict=True,
        )
        self.teacher = teacher_model
        self._freeze_teacher()
        self.reused_teacher_head_idx = int(reused_teacher_head_idx)
        self.cls_kd_weight = float(cls_kd_weight)
        self.reg_kd_weight = float(reg_kd_weight)
        self.loss_reg_kd = MODELS.build(dict(type="GIoULoss", loss_weight=1.0))

    def _freeze_teacher(self) -> None:
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def cuda(self, device: Optional[str] = None):
        self.teacher.cuda(device=device)
        return super().cuda(device=device)

    def to(self, *args, **kwargs):
        self.teacher.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def __setattr__(self, name: str, value: Any) -> None:
        # Match the official implementation: keep the frozen teacher outside
        # the student's module/optimizer traversal.
        if name == "teacher":
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def loss(
        self,
        batch_inputs: Tensor,
        batch_data_samples: Sequence[DetDataSample],
    ) -> dict:
        with torch.no_grad():
            teacher_feats = self.teacher.extract_feat(batch_inputs)
            teacher_outputs = multi_apply(
                self._forward_head_single, teacher_feats, module=self.teacher
            )
        student_feats = self.extract_feat(batch_inputs)
        student_outputs = multi_apply(
            self._forward_head_single, student_feats, module=self
        )
        (
            teacher_cls,
            teacher_bbox,
            teacher_cls_hold,
            teacher_reg_hold,
        ) = teacher_outputs
        student_cls, student_bbox, student_cls_hold, student_reg_hold = student_outputs
        reused_cls, reused_bbox = multi_apply(
            self._reuse_teacher_head,
            teacher_cls_hold,
            teacher_reg_hold,
            student_cls_hold,
            student_reg_hold,
        )

        batch_gt_instances, batch_gt_instances_ignore, batch_img_metas = (
            unpack_gt_instances(batch_data_samples)
        )
        return self._loss_by_feat(
            teacher_cls,
            teacher_bbox,
            student_cls,
            student_bbox,
            reused_cls,
            reused_bbox,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore,
        )

    def _forward_head_single(self, feature: Tensor, module):
        cls_feat = feature
        reg_feat = feature
        cls_hold = feature
        reg_hold = feature
        for idx, cls_conv in enumerate(module.bbox_head.cls_convs):
            cls_feat = cls_conv(cls_feat, activate=False)
            if idx + 1 == self.reused_teacher_head_idx:
                cls_hold = cls_feat
            cls_feat = cls_conv.activate(cls_feat)
        for idx, reg_conv in enumerate(module.bbox_head.reg_convs):
            reg_feat = reg_conv(reg_feat, activate=False)
            if idx + 1 == self.reused_teacher_head_idx:
                reg_hold = reg_feat
            reg_feat = reg_conv.activate(reg_feat)
        return (
            module.bbox_head.retina_cls(cls_feat),
            module.bbox_head.retina_reg(reg_feat),
            cls_hold,
            reg_hold,
        )

    @staticmethod
    def _align_scale(student_feat: Tensor, teacher_feat: Tensor) -> Tensor:
        n, c, h, w = student_feat.shape
        student_flat = student_feat.permute(1, 0, 2, 3).reshape(c, -1)
        teacher_flat = teacher_feat.permute(1, 0, 2, 3).reshape(c, -1)
        student_mean = student_flat.mean(dim=-1, keepdim=True)
        student_std = student_flat.std(dim=-1, keepdim=True)
        teacher_mean = teacher_flat.mean(dim=-1, keepdim=True)
        teacher_std = teacher_flat.std(dim=-1, keepdim=True)
        aligned = (student_flat - student_mean) / (student_std + 1e-6)
        aligned = aligned * teacher_std + teacher_mean
        return aligned.reshape(c, n, h, w).permute(1, 0, 2, 3)

    def _reuse_teacher_head(
        self,
        teacher_cls_feat: Tensor,
        teacher_reg_feat: Tensor,
        student_cls_feat: Tensor,
        student_reg_feat: Tensor,
    ):
        reused_cls = self._align_scale(student_cls_feat, teacher_cls_feat)
        reused_reg = self._align_scale(student_reg_feat, teacher_reg_feat)
        if self.reused_teacher_head_idx != 0:
            reused_cls = F.relu(reused_cls)
            reused_reg = F.relu(reused_reg)
        head = self.teacher.bbox_head
        for idx in range(self.reused_teacher_head_idx, head.stacked_convs):
            reused_cls = head.cls_convs[idx](reused_cls)
            reused_reg = head.reg_convs[idx](reused_reg)
        return head.retina_cls(reused_cls), head.retina_reg(reused_reg)

    def _loss_by_feat(
        self,
        teacher_cls_scores: List[Tensor],
        teacher_bbox_preds: List[Tensor],
        student_cls_scores: List[Tensor],
        student_bbox_preds: List[Tensor],
        reused_cls_scores: List[Tensor],
        reused_bbox_preds: List[Tensor],
        batch_gt_instances,
        batch_img_metas: List[dict],
        batch_gt_instances_ignore=None,
    ) -> dict:
        featmap_sizes = [score.shape[-2:] for score in student_cls_scores]
        device = student_cls_scores[0].device
        anchor_list, valid_flag_list = self.bbox_head.get_anchors(
            featmap_sizes, batch_img_metas, device=device
        )
        targets = self.bbox_head.get_targets(
            anchor_list,
            valid_flag_list,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore,
        )
        (
            labels_list,
            label_weights_list,
            bbox_targets_list,
            bbox_weights_list,
            avg_factor,
        ) = targets
        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        concat_anchors = [cat_boxes(per_image) for per_image in anchor_list]
        level_anchors = images_to_levels(concat_anchors, num_level_anchors)

        losses_cls, losses_bbox = multi_apply(
            self.bbox_head.loss_by_feat_single,
            student_cls_scores,
            student_bbox_preds,
            level_anchors,
            labels_list,
            label_weights_list,
            bbox_targets_list,
            bbox_weights_list,
            avg_factor=avg_factor,
        )
        losses_cls_kd, losses_reg_kd = multi_apply(
            self._prediction_mimicking_single,
            teacher_cls_scores,
            teacher_bbox_preds,
            reused_cls_scores,
            reused_bbox_preds,
            level_anchors,
            label_weights_list,
            avg_factor=avg_factor,
        )
        return dict(
            loss_cls=losses_cls,
            loss_bbox=losses_bbox,
            loss_cls_kd=losses_cls_kd,
            loss_reg_kd=losses_reg_kd,
        )

    def _prediction_mimicking_single(
        self,
        teacher_cls_score: Tensor,
        teacher_bbox_pred: Tensor,
        reused_cls_score: Tensor,
        reused_bbox_pred: Tensor,
        anchors: Tensor,
        label_weights: Tensor,
        avg_factor: float,
    ):
        channels = self.bbox_head.cls_out_channels
        teacher_cls = teacher_cls_score.permute(0, 2, 3, 1).reshape(-1, channels)
        reused_cls = reused_cls_score.permute(0, 2, 3, 1).reshape(-1, channels)
        flat_weights = label_weights.reshape(-1)
        target = teacher_cls.detach().sigmoid()
        cls_loss = F.binary_cross_entropy_with_logits(
            reused_cls, target, reduction="none"
        )
        focal_weight = (reused_cls.sigmoid() - target).abs()
        cls_loss = _weight_reduce_loss(
            cls_loss * focal_weight,
            flat_weights[:, None],
            avg_factor,
        ) * self.cls_kd_weight

        bbox_coder = self.bbox_head.bbox_coder
        teacher_bbox = teacher_bbox_pred.permute(0, 2, 3, 1).reshape(
            -1, bbox_coder.encode_size
        )
        reused_bbox = reused_bbox_pred.permute(0, 2, 3, 1).reshape(
            -1, bbox_coder.encode_size
        )
        flat_anchors = anchors.reshape(-1, anchors.size(-1))
        teacher_decoded = bbox_coder.decode(flat_anchors, teacher_bbox)
        reused_decoded = bbox_coder.decode(flat_anchors, reused_bbox)
        reg_weights = teacher_cls.max(dim=1)[0].sigmoid()
        reg_weights[flat_weights == 0] = 0
        reg_loss = self.loss_reg_kd(
            reused_decoded,
            teacher_decoded.detach(),
            weight=reg_weights,
            avg_factor=avg_factor,
        ) * self.reg_kd_weight
        return cls_loss, reg_loss

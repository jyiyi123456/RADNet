"""Focal and Global Distillation loss for detector feature maps.

This is an MMDetection 3.x adaptation of the official FGD implementation:
https://github.com/yzd-v/FGD
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample


@MODELS.register_module()
class FGDLoss(BaseModule):
    """Apply the official FGD objective to all selected FPN levels."""

    def __init__(
        self,
        channels: int = 256,
        temperature: float = 0.5,
        alpha_fgd: float = 1e-3,
        beta_fgd: float = 5e-4,
        gamma_fgd: float = 5e-4,
        lambda_fgd: float = 5e-6,
        num_levels: int = 5,
        init_cfg=None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.temperature = float(temperature)
        self.alpha_fgd = float(alpha_fgd)
        self.beta_fgd = float(beta_fgd)
        self.gamma_fgd = float(gamma_fgd)
        self.lambda_fgd = float(lambda_fgd)
        self.num_levels = int(num_levels)

        self.conv_mask_s = nn.ModuleList(
            [nn.Conv2d(channels, 1, kernel_size=1) for _ in range(num_levels)]
        )
        self.conv_mask_t = nn.ModuleList(
            [nn.Conv2d(channels, 1, kernel_size=1) for _ in range(num_levels)]
        )
        self.channel_add_s = nn.ModuleList(
            [self._make_channel_add(channels) for _ in range(num_levels)]
        )
        self.channel_add_t = nn.ModuleList(
            [self._make_channel_add(channels) for _ in range(num_levels)]
        )
        self.reset_parameters()

    @staticmethod
    def _make_channel_add(channels: int) -> nn.Sequential:
        hidden = max(channels // 2, 1)
        return nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.LayerNorm([hidden, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )

    def reset_parameters(self) -> None:
        for conv in list(self.conv_mask_s) + list(self.conv_mask_t):
            nn.init.kaiming_normal_(conv.weight, mode="fan_in")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        for block in list(self.channel_add_s) + list(self.channel_add_t):
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)

    def _attention(self, feature: torch.Tensor):
        n, c, h, w = feature.shape
        value = feature.abs()
        spatial = value.mean(dim=1)
        spatial = (h * w * F.softmax(spatial.flatten(1) / self.temperature, dim=1)).view(
            n, h, w
        )
        channel = value.mean(dim=(2, 3))
        channel = c * F.softmax(channel / self.temperature, dim=1)
        return spatial, channel

    @staticmethod
    def _foreground_masks(
        reference: torch.Tensor,
        data_samples: Sequence[DetDataSample],
    ):
        n, _, h, w = reference.shape
        foreground = reference.new_zeros((n, h, w))
        background = reference.new_ones((n, h, w))

        for batch_idx, sample in enumerate(data_samples):
            boxes = sample.gt_instances.bboxes
            if boxes.numel() == 0:
                background[batch_idx] /= background[batch_idx].sum().clamp_min(1.0)
                continue
            img_h, img_w = sample.metainfo["img_shape"][:2]
            scaled = boxes.new_empty(boxes.shape)
            scaled[:, 0::2] = boxes[:, 0::2] / float(img_w) * w
            scaled[:, 1::2] = boxes[:, 1::2] / float(img_h) * h
            x1 = scaled[:, 0].floor().long().clamp(0, w - 1)
            y1 = scaled[:, 1].floor().long().clamp(0, h - 1)
            x2 = scaled[:, 2].ceil().long().clamp(0, w - 1)
            y2 = scaled[:, 3].ceil().long().clamp(0, h - 1)
            areas = 1.0 / ((x2 - x1 + 1).float() * (y2 - y1 + 1).float()).clamp_min(1.0)
            for obj_idx in range(boxes.shape[0]):
                region = foreground[batch_idx, y1[obj_idx] : y2[obj_idx] + 1,
                                    x1[obj_idx] : x2[obj_idx] + 1]
                foreground[batch_idx, y1[obj_idx] : y2[obj_idx] + 1,
                           x1[obj_idx] : x2[obj_idx] + 1] = torch.maximum(
                    region, areas[obj_idx]
                )
            background[batch_idx] = (foreground[batch_idx] == 0).to(reference.dtype)
            background[batch_idx] /= background[batch_idx].sum().clamp_min(1.0)
        return foreground, background

    @staticmethod
    def _spatial_pool(feature: torch.Tensor, conv_mask: nn.Module) -> torch.Tensor:
        n, c, h, w = feature.shape
        context_mask = F.softmax(conv_mask(feature).view(n, 1, h * w), dim=2)
        context = torch.matmul(feature.view(n, c, h * w).unsqueeze(1),
                               context_mask.unsqueeze(-1))
        return context.view(n, c, 1, 1)

    def _single_level(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        data_samples: Sequence[DetDataSample],
        level: int,
    ) -> torch.Tensor:
        teacher = teacher.detach()
        s_spatial, s_channel = self._attention(student)
        t_spatial, t_channel = self._attention(teacher)
        mask_fg, mask_bg = self._foreground_masks(teacher, data_samples)

        spatial_weight = t_spatial.unsqueeze(1).sqrt()
        channel_weight = t_channel[:, :, None, None].sqrt()
        weighted_s = student * spatial_weight * channel_weight
        weighted_t = teacher * spatial_weight * channel_weight
        fg_loss = F.mse_loss(
            weighted_s * mask_fg.unsqueeze(1).sqrt(),
            weighted_t * mask_fg.unsqueeze(1).sqrt(),
            reduction="sum",
        ) / student.shape[0]
        bg_loss = F.mse_loss(
            weighted_s * mask_bg.unsqueeze(1).sqrt(),
            weighted_t * mask_bg.unsqueeze(1).sqrt(),
            reduction="sum",
        ) / student.shape[0]
        mask_loss = (
            (s_channel - t_channel).abs().sum()
            + (s_spatial - t_spatial).abs().sum()
        ) / student.shape[0]

        context_s = self._spatial_pool(student, self.conv_mask_s[level])
        context_t = self._spatial_pool(teacher, self.conv_mask_t[level])
        relation_s = student + self.channel_add_s[level](context_s)
        relation_t = teacher + self.channel_add_t[level](context_t)
        relation_loss = F.mse_loss(relation_s, relation_t, reduction="sum") / student.shape[0]

        return (
            self.alpha_fgd * fg_loss
            + self.beta_fgd * bg_loss
            + self.gamma_fgd * mask_loss
            + self.lambda_fgd * relation_loss
        )

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
        data_samples: Sequence[DetDataSample],
    ):
        if len(student_feats) != len(teacher_feats):
            raise ValueError("Student and teacher must expose the same number of FPN levels.")
        if len(student_feats) > self.num_levels:
            raise ValueError("FGDLoss was configured with too few level-specific modules.")
        return {
            f"loss_fgd_p{level + 3}": self._single_level(
                student, teacher, data_samples, level
            )
            for level, (student, teacher) in enumerate(zip(student_feats, teacher_feats))
        }

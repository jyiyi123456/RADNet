"""Hinge GAN 损失实现，用于 GAN 蒸馏。"""

from __future__ import annotations

from typing import Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from mmdet.registry import MODELS

ScoreType = Union[Tensor, Sequence[Tensor]]


def _mean_over_levels(scores: ScoreType, level_weights: Tensor | None = None) -> Tensor:
    """对多层判别器输出做平均，可选按照指定权重加权。"""
    if isinstance(scores, Tensor):
        value = scores.mean()
        if level_weights is not None:
            if level_weights.numel() != 1:
                raise ValueError("权重长度需要与输入层数一致。")
            return value * level_weights[0]
        return value
    stacked = torch.stack([score.mean() for score in scores], dim=0)
    if level_weights is not None:
        if stacked.shape[0] != level_weights.numel():
            raise ValueError("权重长度需要与输入层数一致。")
        weights = level_weights.to(stacked.device)
        return (stacked * weights).sum()
    return stacked.mean()


@MODELS.register_module()
class HingeGANLoss(torch.nn.Module):
    """支持层权重的 Hinge GAN 损失。"""

    def __init__(self, loss_weight: float = 1.0, level_weights: Sequence[float] | None = None) -> None:
        super().__init__()
        self.loss_weight = loss_weight
        if level_weights is not None:
            weights = torch.tensor(level_weights, dtype=torch.float32)
            if torch.any(weights < 0):
                raise ValueError("权重数值必须为非负。")
            if weights.sum() == 0:
                raise ValueError("权重之和不能为零。")
            self.register_buffer("level_weights", weights / weights.sum())
        else:
            self.level_weights = None

    def discriminator_loss(
        self,
        real_scores: ScoreType,
        fake_scores: ScoreType,
    ) -> dict:
        mean_real = _mean_over_levels(real_scores, self.level_weights)
        mean_fake = _mean_over_levels(fake_scores, self.level_weights)
        loss_real = F.relu(1.0 - mean_real)
        loss_fake = F.relu(1.0 + mean_fake)
        loss = 0.5 * (loss_real + loss_fake) * self.loss_weight
        return {
            "loss_d": loss,
            "d_real": loss_real.detach(),
            "d_fake": loss_fake.detach(),
            "score_real": mean_real.detach(),
            "score_fake": mean_fake.detach(),
        }

    def generator_loss(self, fake_scores: ScoreType) -> dict:
        mean_fake = _mean_over_levels(fake_scores, self.level_weights)
        loss = (-mean_fake) * self.loss_weight
        return {"loss_g": loss, "score_fake": mean_fake.detach()}

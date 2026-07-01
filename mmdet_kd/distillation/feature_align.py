"""知识蒸馏中的特征对齐模块。"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn

from mmdet.registry import MODELS


@MODELS.register_module()
class FeatureAlign(nn.Module):
    """逐层应用 1x1 卷积，将学生特征映射到教师空间。"""

    def __init__(
        self,
        in_channels: int = 256,
        out_channels: int = 256,
        num_levels: int = 5,
        with_relu: bool = False,
    ) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.align_layers = nn.ModuleList()
        for _ in range(num_levels):
            layers = [nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)]
            if with_relu:
                layers.append(nn.ReLU(inplace=True))
            self.align_layers.append(nn.Sequential(*layers))

    def forward(self, feats: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        if len(feats) < self.num_levels:
            raise ValueError(f"Expected {self.num_levels} levels but received {len(feats)}.")
        aligned = []
        for idx, layer in enumerate(self.align_layers):
            # 每层使用独立的 1x1 卷积做线性对齐
            aligned.append(layer(feats[idx]))
        return tuple(aligned)

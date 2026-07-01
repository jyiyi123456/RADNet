"""GAN 知识蒸馏相关的辅助函数。"""

from __future__ import annotations

from typing import Tuple

import torch


def project_bbox_to_feature(
    bbox: torch.Tensor,
    stride: int,
    feat_h: int,
    feat_w: int,
) -> Tuple[int, int, int, int]:
    """将像素坐标下的框映射到特征图坐标。"""
    x1 = max(int(torch.floor(bbox[0] / stride).item()), 0)
    y1 = max(int(torch.floor(bbox[1] / stride).item()), 0)
    x2 = min(int(torch.ceil(bbox[2] / stride).item()), feat_w - 1)
    y2 = min(int(torch.ceil(bbox[3] / stride).item()), feat_h - 1)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    # 转换为左闭右开的索引范围，方便后续切片
    x2 = min(x2 + 1, feat_w)
    y2 = min(y2 + 1, feat_h)
    return x1, y1, x2, y2


def compute_decay_weight(
    distance: float,
    max_distance: int,
    min_weight: float,
    max_weight: float,
) -> float:
    """为邻域区域计算线性衰减权重。"""
    if isinstance(distance, torch.Tensor):
        if max_distance <= 0:
            return torch.full_like(distance, min_weight)
        norm = (distance / max_distance).clamp_(0.0, 1.0)
        weight = max_weight - (max_weight - min_weight) * norm
        return torch.clamp(weight, min=min_weight)
    else:
        if max_distance <= 0:
            return min_weight
        norm = max(0.0, min(distance / max_distance, 1.0))
        weight = max_weight - (max_weight - min_weight) * norm
        return max(weight, min_weight)


def bbox_area_on_level(x1: int, y1: int, x2: int, y2: int) -> int:
    """计算特征图尺度下的框面积。"""
    return max(0, x2 - x1) * max(0, y2 - y1)

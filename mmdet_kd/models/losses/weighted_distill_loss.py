"""Region-weighted feature distillation loss with smooth, GT-aware masks."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.structures.det_data_sample import DetDataSample

from ...distillation.utils import project_bbox_to_feature


@MODELS.register_module()
class WeightedFeatureDistillLoss(nn.Module):
    """Compute weighted L2 distance between teacher and student feature maps."""

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32, 64, 128),
        alpha_min: float = 0.8,
        alpha_max: float = 1.3,
        alpha_tau: float = 4096.0,
        level_scale_gamma: float = 0.5,
        beta_ratio: float = 0.2,
        beta_min_radius: int = 2,
        beta_max_radius: int = 8,
        beta_sigma_ratio: float = 0.5,
        lambda_weight: float = 0.05,
        bg_lambda_min: float = 0.02,
        bg_lambda_max: float = 0.08,
        bg_gamma: float = 60.0,
        small_object_threshold: float = 32 * 32,
        normalize_masks: bool = True,
        stats_topk_ratio: float = 0.1,
        reduction: str = "mean",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.strides = strides
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.alpha_tau = alpha_tau
        self.level_scale_gamma = level_scale_gamma
        self.beta_ratio = beta_ratio
        self.beta_min_radius = beta_min_radius
        self.beta_max_radius = beta_max_radius
        self.beta_sigma_ratio = beta_sigma_ratio
        self.lambda_weight = lambda_weight
        self.bg_lambda_min = bg_lambda_min
        self.bg_lambda_max = bg_lambda_max
        self.bg_gamma = bg_gamma
        self.small_object_threshold = small_object_threshold
        self.normalize_masks = normalize_masks
        self.stats_topk_ratio = stats_topk_ratio
        self.reduction = reduction
        self.eps = eps

        self._coord_cache: Dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_weight_maps: Tuple[torch.Tensor, ...] | None = None
        self._last_teacher_maps: Tuple[torch.Tensor, ...] | None = None

        max_stride = max(self.strides)
        self._level_scales = {s: (max_stride / s) ** self.level_scale_gamma for s in self.strides}

    def _coordinate_grid(
        self,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (h, w, str(device), dtype)
        if cache_key not in self._coord_cache:
            ys, xs = torch.meshgrid(
                torch.arange(h, device=device, dtype=dtype),
                torch.arange(w, device=device, dtype=dtype),
                indexing="ij",
            )
            self._coord_cache[cache_key] = (ys, xs)
        return self._coord_cache[cache_key]

    def _compute_alpha(self, area: torch.Tensor, stride: int) -> float:
        area = torch.clamp(area, min=self.eps)
        base = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.exp(
            -area / max(self.alpha_tau, self.eps)
        )
        scale = self._level_scales.get(stride, 1.0)
        return float(base * scale)

    def _compute_radius(self, width: int, height: int) -> int:
        base = max(width, height) * self.beta_ratio
        radius = int(max(self.beta_min_radius, min(self.beta_max_radius, base)))
        return radius

    def _weight_mask(
        self,
        bboxes: torch.Tensor,
        feat_shape: torch.Size,
        stride: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        h, w = feat_shape[-2], feat_shape[-1]
        mask = torch.full((h, w), self.lambda_weight, device=device, dtype=dtype)
        if bboxes.numel() == 0:
            return mask

        ys, xs = self._coordinate_grid(h, w, device, dtype)
        distance_map = torch.full((h, w), float("inf"), device=device, dtype=dtype)

        for bbox in bboxes:
            x1, y1, x2, y2 = project_bbox_to_feature(bbox, stride, h, w)
            if x2 <= x1 or y2 <= y1:
                continue

            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            alpha = self._compute_alpha(area, stride)
            mask[y1:y2, x1:x2] = torch.maximum(
                mask[y1:y2, x1:x2],
                torch.full_like(mask[y1:y2, x1:x2], alpha),
            )

            radius = self._compute_radius(x2 - x1, y2 - y1)
            if radius > 0:
                y_start = max(0, y1 - radius)
                y_end = min(h, y2 + radius)
                x_start = max(0, x1 - radius)
                x_end = min(w, x2 + radius)

                sub_mask = mask[y_start:y_end, x_start:x_end]
                sub_y = ys[y_start:y_end, x_start:x_end]
                sub_x = xs[y_start:y_end, x_start:x_end]

                dist_y = torch.minimum((sub_y - y1).abs(), (sub_y - (y2 - 1)).abs())
                dist_x = torch.minimum((sub_x - x1).abs(), (sub_x - (x2 - 1)).abs())
                dist = torch.sqrt(dist_y**2 + dist_x**2)
                sigma = max(radius * self.beta_sigma_ratio, 1e-3)
                gaussian = alpha * torch.exp(-(dist**2) / (2 * sigma**2))
                gaussian = torch.clamp(gaussian, min=self.lambda_weight)
                sub_mask[:] = torch.maximum(sub_mask, gaussian)

            cx_feat = ((bbox[0] + bbox[2]) * 0.5) / stride
            cy_feat = ((bbox[1] + bbox[3]) * 0.5) / stride
            center_dist = (xs - cx_feat) ** 2 + (ys - cy_feat) ** 2
            distance_map = torch.minimum(distance_map, center_dist * (stride**2))

        if torch.isfinite(distance_map).any():
            bg_dist = torch.sqrt(distance_map.clamp_min(0.0))
            bg_weights = self.bg_lambda_min + (self.bg_lambda_max - self.bg_lambda_min) * torch.exp(
                -bg_dist / max(self.bg_gamma, self.eps)
            )
            mask = torch.maximum(mask, bg_weights)

        if self.normalize_masks:
            norm = mask.mean().clamp_min(self.eps)
            mask = mask / norm
            mask = torch.clamp(mask, min=self.lambda_weight * 0.5)

        return mask

    def forward(
        self,
        student_feats: Sequence[torch.Tensor],
        teacher_feats: Sequence[torch.Tensor],
        data_samples: Sequence[DetDataSample],
        teacher_conf_maps: Optional[Sequence[torch.Tensor]] = None,
    ) -> dict:
        assert len(student_feats) == len(teacher_feats)
        device = student_feats[0].device
        dtype = student_feats[0].dtype

        total_loss = torch.zeros(1, device=device, dtype=dtype)
        total_weight = torch.zeros(1, device=device, dtype=dtype)
        debug_weights = []
        debug_teacher_maps = [] if teacher_conf_maps is not None else None
        level_means = []
        level_topk = []
        bg_means = []

        for level, (s_feat, t_feat, stride) in enumerate(zip(student_feats, teacher_feats, self.strides)):
            if s_feat.shape != t_feat.shape:
                raise ValueError(f"Feature shapes differ at level {level}: {s_feat.shape} vs {t_feat.shape}")

            b, c, h, w = s_feat.shape
            weights = torch.full((b, 1, h, w), self.lambda_weight, device=device, dtype=dtype)

            teacher_map_level = None
            if teacher_conf_maps is not None:
                teacher_map_level = teacher_conf_maps[level].detach()
                if teacher_map_level.shape[-2:] != (h, w):
                    teacher_map_level = F.interpolate(
                        teacher_map_level, size=(h, w), mode="bilinear", align_corners=False
                    )
                teacher_map_level = teacher_map_level.to(device=device, dtype=dtype)

            for idx, data_sample in enumerate(data_samples):
                gt_instances = getattr(data_sample, "gt_instances", None)
                if gt_instances is None or gt_instances.bboxes.numel() == 0:
                    continue
                bboxes = gt_instances.bboxes.to(device)
                mask = self._weight_mask(bboxes, s_feat.shape, stride, device, dtype)
                weights[idx, 0] = mask

            if teacher_map_level is not None:
                weights = torch.maximum(weights, self.lambda_weight + teacher_map_level)

            diff = (s_feat - t_feat) ** 2
            expanded_weights = weights.expand(-1, c, -1, -1)
            level_loss = (expanded_weights * diff).sum()
            level_weight = expanded_weights.sum().clamp_min(self.eps)

            total_loss += level_loss
            total_weight += level_weight
            debug_weights.append(weights.detach())
            if debug_teacher_maps is not None:
                debug_teacher_maps.append(teacher_map_level.detach() if teacher_map_level is not None else None)

            level_means.append(weights.mean())
            if self.stats_topk_ratio > 0:
                flat_weights = weights.reshape(-1)
                k = max(int(flat_weights.numel() * self.stats_topk_ratio), 1)
                topk_mean = flat_weights.topk(k).values.mean()
                level_topk.append(topk_mean)
            bg_mask = weights[weights <= self.bg_lambda_max + 1e-6]
            if bg_mask.numel() > 0:
                bg_means.append(bg_mask.mean())

        if self.reduction == "mean":
            loss = total_loss / torch.clamp(total_weight, min=self.eps)
        elif self.reduction == "sum":
            loss = total_loss
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")

        self._last_weight_maps = tuple(debug_weights)
        if debug_teacher_maps is not None:
            self._last_teacher_maps = tuple(debug_teacher_maps)
        else:
            self._last_teacher_maps = None

        metrics = {
            "loss_distill": loss.squeeze(0),
            "distill_weight_sum": total_weight.detach().squeeze(0),
        }
        if level_means:
            metrics["mask_mean"] = torch.stack(level_means).mean().detach()
        if level_topk:
            metrics["mask_topk_mean"] = torch.stack(level_topk).mean().detach()
        if bg_means:
            metrics["mask_bg_mean"] = torch.stack(bg_means).mean().detach()

        return metrics

"""FPN 判别器，用于 GAN 蒸馏的特征二分类。"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from mmdet.registry import MODELS


def _maybe_spectral_norm(module: nn.Module, enable: bool) -> nn.Module:
    """根据配置决定是否应用谱归一化。"""
    if enable:
        return nn.utils.spectral_norm(module)
    return module


class SafeInstanceNorm2d(nn.InstanceNorm2d):
    """避免在 1x1 特征图上触发 InstanceNorm 的退化情况。"""

    def __init__(self, num_features: int, **kwargs) -> None:
        super().__init__(num_features, **kwargs)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.dim() == 4 and input.shape[-1] * input.shape[-2] <= 1:
            return input
        return super().forward(input)


@MODELS.register_module()
class FPNDiscriminator(nn.Module):
    """对 RetinaNet FPN 多尺度特征做判别。"""

    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: Sequence[int] = (128, 64, 32),
        num_levels: int = 5,
        spectral_norm: bool = True,
        activation: str = "leaky_relu",
        selected_levels: Sequence[int] | None = None,
        norm_type: Optional[str] = "instance",
    ) -> None:
        super().__init__()
        if selected_levels is not None:
            levels = list(dict.fromkeys(sorted(selected_levels)))
            if not levels:
                raise ValueError("selected_levels 至少保留一个层级")
            if levels[0] < 0:
                raise ValueError("selected_levels 不能包含负索引")
            self.selected_levels = tuple(levels)
        else:
            self.selected_levels = tuple(range(num_levels))
        self.num_levels = len(self.selected_levels)
        self._max_level_index = max(self.selected_levels)

        if activation == "leaky_relu":
            act_cls = nn.LeakyReLU
            act_kwargs = dict(negative_slope=0.2, inplace=True)
        elif activation == "relu":
            act_cls = nn.ReLU
            act_kwargs = dict(inplace=True)
        else:
            raise ValueError(f"Unsupported activation type: {activation}")

        # 为每个尺度构建独立的判别头
        self.discriminators = nn.ModuleList(
            [
                self._make_single_discriminator(
                    in_channels,
                    hidden_channels,
                    spectral_norm,
                    act_cls,
                    act_kwargs,
                    norm_type,
                )
                for _ in self.selected_levels
            ]
        )

    @staticmethod
    def _make_single_discriminator(
        in_channels: int,
        hidden_channels: Sequence[int],
        spectral_norm: bool,
        act_cls: type[nn.Module],
        act_kwargs: dict,
        norm_type: Optional[str],
    ) -> nn.Sequential:
        def build_norm_layer(channels: int) -> Optional[nn.Module]:
            if norm_type is None:
                return None
            norm_name = norm_type.lower()
            if norm_name == "none":
                return None
            if norm_name in {"instance", "in"}:
                return SafeInstanceNorm2d(channels, affine=True, track_running_stats=False)
            if norm_name in {"batch_eval", "bn_eval"}:
                layer = nn.BatchNorm2d(channels)
                layer.eval()
                for param in layer.parameters():
                    param.requires_grad = False
                return layer
            if norm_name in {"batch", "bn"}:
                return nn.BatchNorm2d(channels)
            if norm_name in {"group", "gn"}:
                return nn.GroupNorm(32 if channels >= 32 else 1, channels)
            raise ValueError(f"Unsupported norm type: {norm_type}")

        layers: List[nn.Module] = []
        prev_channels = in_channels
        for channels in hidden_channels:
            conv = nn.Conv2d(prev_channels, channels, kernel_size=3, stride=2, padding=1)
            layers.append(_maybe_spectral_norm(conv, spectral_norm))
            norm_layer = build_norm_layer(channels)
            if norm_layer is not None:
                layers.append(norm_layer)
            layers.append(act_cls(**act_kwargs))
            prev_channels = channels
        layers.append(_maybe_spectral_norm(nn.Conv2d(prev_channels, 1, kernel_size=1), spectral_norm))
        layers.append(nn.AdaptiveAvgPool2d(1))
        layers.append(nn.Flatten())
        return nn.Sequential(*layers)

    def forward(self, feats: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        """逐个尺度执行判别。"""
        if len(feats) <= self._max_level_index:
            raise ValueError(
                f"Expected at least {self._max_level_index + 1} feature levels, received {len(feats)}."
            )
        outputs: List[torch.Tensor] = []
        for disc, level_idx in zip(self.discriminators, self.selected_levels):
            feat = feats[level_idx]
            outputs.append(disc(feat))
        return tuple(outputs)

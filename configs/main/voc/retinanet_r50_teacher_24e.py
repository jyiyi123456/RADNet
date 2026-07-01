"""RetinaNet-R50-FPN teacher on VOC0712 (24e, single-card friendly)."""

from __future__ import annotations

import os

_base_ = [
    "./_voc0712_common.py",
    "../../_base_/models/retinanet_r50_fpn.py",
    "../../_base_/default_runtime.py",
]

teacher_backbone_pretrain = os.environ.get(
    "TEACHER_BACKBONE_PRETRAIN", "checkpoints/teacher/resnet50_imagenet.pth"
).replace("\\", "/")

model = dict(
    backbone=dict(
        init_cfg=dict(
            type="Pretrained",
            checkpoint=teacher_backbone_pretrain,
            prefix="backbone.",
        )
    ),
    bbox_head=dict(num_classes=20),
)

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=0.0025, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)

param_scheduler = [
    dict(
        type="LinearLR",
        begin=0,
        end=500,
        start_factor=0.1,
        by_epoch=False,
    ),
    dict(
        type="MultiStepLR",
        begin=0,
        end=24,
        by_epoch=True,
        milestones=[16, 22],
        gamma=0.1,
    ),
]

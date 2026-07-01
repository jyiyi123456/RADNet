"""RetinaNet-R18-FPN baseline on VisDrone2019-DET (12e, no KD)."""

from __future__ import annotations

import os

_base_ = [
    "./_visdrone_common.py",
    "../../_base_/models/retinanet_r18_fpn.py",
    "../../_base_/default_runtime.py",
]

student_backbone_pretrain = os.environ.get(
    "STUDENT_BACKBONE_PRETRAIN", "checkpoints/student/resnet18_imagenet.pth"
).replace("\\", "/")

model = dict(
    backbone=dict(
        init_cfg=dict(
            type="Pretrained",
            checkpoint=student_backbone_pretrain,
            prefix="backbone.",
        )
    ),
    bbox_head=dict(num_classes=10),
    test_cfg=dict(max_per_img=500),
)

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=0.0025, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)

work_dir = "work_dirs/main/visdrone/baseline_12e/seed0"

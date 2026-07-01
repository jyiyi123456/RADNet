"""RAD R50->R18 on VisDrone2019-DET (12e)."""

from __future__ import annotations

import os
import json

_base_ = ["../coco/rad2_r50_to_r18_12e.py"]

custom_imports = dict(
    imports=[
        "mmdet_kd",
        "mmdet_kd.models.detectors.rad3_detector",
    ],
    allow_failed_imports=False,
)


def _load_dataset_paths() -> dict:
    search_root = os.path.abspath(os.getcwd())
    while True:
        candidate = os.path.join(search_root, "dataset_paths.json")
        if os.path.isfile(candidate):
            stream = open(candidate, "r", encoding="utf-8")
            try:
                return json.load(stream)
            finally:
                stream.close()
        parent = os.path.dirname(search_root)
        if parent == search_root:
            break
        search_root = parent
    raise FileNotFoundError("Cannot locate dataset_paths.json from the current working directory.")


_dataset_paths = _load_dataset_paths()

data_root = os.environ.get("VISDRONE_ROOT", _dataset_paths["visdrone_root"]).replace("\\", "/").rstrip("/") + "/"
train_ann_file = os.environ.get(
    "VISDRONE_TRAIN_ANN",
    _dataset_paths.get("visdrone_yolov8x_pseudo_train_ann", _dataset_paths.get("visdrone_train_ann")),
).replace("\\", "/")
val_ann_file = os.environ.get(
    "VISDRONE_VAL_ANN",
    _dataset_paths.get("visdrone_val_ann", data_root + "VisDrone2019-DET-val/annotations/val.json"),
).replace("\\", "/")
teacher_checkpoint = os.environ.get(
    "VISDRONE_TEACHER_CHECKPOINT",
    "work_dirs/main/visdrone/teacher_12e/seed0/epoch_12.pth",
).replace("\\", "/")
student_backbone_pretrain = os.environ.get(
    "STUDENT_BACKBONE_PRETRAIN", "checkpoints/student/resnet18_imagenet.pth"
).replace("\\", "/")
teacher_backbone_pretrain = os.environ.get(
    "TEACHER_BACKBONE_PRETRAIN", "checkpoints/teacher/resnet50_imagenet.pth"
).replace("\\", "/")

visdrone_classes = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)
metainfo = dict(classes=visdrone_classes)
backend_args = None

train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackDetInputs"),
]

test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        ann_file=train_ann_file,
        data_prefix=dict(img="VisDrone2019-DET-train/images/"),
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=True, min_size=16),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img="VisDrone2019-DET-val/images/"),
        metainfo=metainfo,
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=val_ann_file,
    metric="bbox",
    backend_args=backend_args,
    classwise=True,
)
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
    param_scheduler=dict(type="ParamSchedulerHook"),
    checkpoint=dict(
        type="CheckpointHook",
        interval=1,
        max_keep_ckpts=3,
        save_best="coco/bbox_mAP",
        rule="greater",
    ),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="DetVisualizationHook"),
)

model = dict(
    type="RAD3Detector",
    student=dict(
        backbone=dict(
            init_cfg=dict(
                type="Pretrained",
                checkpoint=student_backbone_pretrain,
                prefix="backbone.",
            )
        ),
        bbox_head=dict(num_classes=10),
        test_cfg=dict(max_per_img=500),
    ),
    teacher=dict(
        backbone=dict(
            init_cfg=dict(
                type="Pretrained",
                checkpoint=teacher_backbone_pretrain,
                prefix="backbone.",
            )
        ),
        bbox_head=dict(num_classes=10),
        test_cfg=dict(max_per_img=500),
    ),
    head_distill_loss=dict(num_classes=10),
    kd_cfg=dict(
        d_steps=1,
        g_steps=1,
        teacher_checkpoint=teacher_checkpoint,
    ),
)

optim_wrapper = dict(
    constructor="GANKDOptimWrapperConstructor",
    discriminator=dict(
        type="OptimWrapper",
        optimizer=dict(type="Adam", lr=1e-05, betas=(0.5, 0.999), weight_decay=0.0),
        clip_grad=dict(max_norm=0.5, norm_type=2),
    ),
    student=dict(
        type="OptimWrapper",
        optimizer=dict(type="SGD", lr=0.00125, momentum=0.9, weight_decay=1e-4),
        clip_grad=dict(max_norm=5.0, norm_type=2),
    ),
)

work_dir = "work_dirs/main/visdrone/rad_r50_to_r18_12e/seed0"

"""VOC0712 full GAN-KD config derived from the existing COCO E0-3 template."""

from __future__ import annotations

import os

_base_ = ["../coco/rad_r50_to_r18_24e_corrected.py"]

voc_root = os.environ.get("VOC_ROOT", "data/VOCdevkit").replace("\\", "/")
if not voc_root.endswith("/"):
    voc_root += "/"

teacher_checkpoint = os.environ.get(
    "VOC_TEACHER_CHECKPOINT",
    "work_dirs/main/voc/teacher_24e/epoch_24.pth",
).replace("\\", "/")
student_backbone_pretrain = os.environ.get(
    "STUDENT_BACKBONE_PRETRAIN", "checkpoints/student/resnet18_imagenet.pth"
).replace("\\", "/")
teacher_backbone_pretrain = os.environ.get(
    "TEACHER_BACKBONE_PRETRAIN", "checkpoints/teacher/resnet50_imagenet.pth"
).replace("\\", "/")

voc_classes = (
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)
metainfo = dict(classes=voc_classes)
backend_args = None
voc2012_root = voc_root + "VOC2012/"
has_voc2012 = os.path.isdir(voc2012_root)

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

if has_voc2012:
    train_dataset = dict(
        type="ConcatDataset",
        datasets=[
            dict(
                type="VOCDataset",
                data_root=voc_root,
                ann_file="VOC2007/ImageSets/Main/trainval.txt",
                data_prefix=dict(sub_data_root="VOC2007/"),
                metainfo=metainfo,
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=train_pipeline,
                backend_args=backend_args,
            ),
            dict(
                type="VOCDataset",
                data_root=voc_root,
                ann_file="VOC2012/ImageSets/Main/trainval.txt",
                data_prefix=dict(sub_data_root="VOC2012/"),
                metainfo=metainfo,
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=train_pipeline,
                backend_args=backend_args,
            ),
        ],
    )
else:
    train_dataset = dict(
        type="VOCDataset",
        data_root=voc_root,
        ann_file="VOC2007/ImageSets/Main/trainval.txt",
        data_prefix=dict(sub_data_root="VOC2007/"),
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args,
    )

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=train_dataset,
)

val_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="VOCDataset",
        data_root=voc_root,
        ann_file="VOC2007/ImageSets/Main/test.txt",
        data_prefix=dict(sub_data_root="VOC2007/"),
        metainfo=metainfo,
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(_delete_=True, type="VOCMetric", metric="mAP", eval_mode="11points")
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)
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
        save_best="pascal_voc/mAP",
        rule="greater",
    ),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="DetVisualizationHook"),
)

auto_scale_lr = dict(enable=False, base_batch_size=16)

model = dict(
    student=dict(
        backbone=dict(
            init_cfg=dict(
                type="Pretrained",
                checkpoint=student_backbone_pretrain,
                prefix="backbone.",
            )
        ),
        bbox_head=dict(num_classes=20),
    ),
    teacher=dict(
        backbone=dict(
            init_cfg=dict(
                type="Pretrained",
                checkpoint=teacher_backbone_pretrain,
                prefix="backbone.",
            )
        ),
        bbox_head=dict(num_classes=20),
    ),
    head_distill_loss=dict(num_classes=20),
    kd_cfg=dict(teacher_checkpoint=teacher_checkpoint),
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


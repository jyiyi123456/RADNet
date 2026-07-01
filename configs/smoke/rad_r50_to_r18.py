"""GAN-KD smoke-test config that reuses the official setup but points to COCO_mini."""

from __future__ import annotations

import os

_base_ = [
    "../main/coco/rad_r50_to_r18_12e.py",
]

# ----------------------------------------------------------------------
# Mini COCO dataset overrides
# ----------------------------------------------------------------------
data_root = os.environ.get("COCO_MINI_ROOT", "data/COCO_mini").replace("\\", "/").rstrip("/") + "/"

backend_args = None

train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="Resize", scale=(800, 512), keep_ratio=True),
    dict(type="PackDetInputs"),
]

test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="Resize", scale=(800, 512), keep_ratio=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=1,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=True),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        ann_file="annotations/instances_train2017.json",
        data_prefix=dict(img="train2017/"),
        pipeline=train_pipeline,
        filter_cfg=dict(filter_empty_gt=False),
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        ann_file="annotations/instances_val2017.json",
        data_prefix=dict(img="val2017/"),
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=data_root + "annotations/instances_val2017.json",
    metric="bbox",
    backend_args=backend_args,
)
test_evaluator = val_evaluator

# Keep the run extremely short - just enough to ensure the pipeline is correct.
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=3, val_interval=1)

# Faster logging/checkpointing for smoke test
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=1, save_best=None),
    logger=dict(type="LoggerHook", interval=10),
)

# Relax the dynamic discriminator hook to avoid unnecessary adjustments on tiny data.
custom_hooks = [
    dict(type="GANKDEpochSyncHook"),
    dict(
        type="GANKDDynamicDiscriminatorHook",
        adjust_interval=40,
        ema_alpha=0.2,
        score_high=0.2,
        score_low=-0.2,
        loss_high=0.8,
        loss_low=0.15,
        lr_step_up=1.05,
        lr_step_down=0.95,
        lr_min=5e-05,
        lr_max=3e-04,
        lambda_step_up=1.02,
        lambda_step_down=0.94,
        lambda_min=0.05,
        lambda_max=0.12,
    ),
    dict(
        type="GANKDLambdaScheduleHook",
        stage1_epochs=1,
        stage2_epochs=2,
        stage3_warmup_epochs=1,
        lambda_stage1=0.0,
        lambda_stage2=0.10,
        lambda_stage3_warmup=0.07,
        lambda_stage3=0.04,
        lambda_stage3_high=0.06,
        score_promote_threshold=0.05,
        score_drop_threshold=0.07,
        promote_patience=20,
        drop_patience=10,
        lambda_drop=0.02,
        distill_stage1=0.0,
        distill_stage2=0.9,
        distill_stage3_warmup=0.65,
        distill_stage3=0.45,
        distill_stage3_high=0.55,
        distill_drop=0.35,
        head_stage1=0.3,
        head_stage2=0.7,
        head_stage3_warmup=0.85,
        head_stage3=1.0,
        head_stage3_high=1.1,
        head_drop=0.5,
    ),
    dict(type="EMAHook", begin_epoch=2, momentum=5e-04, update_buffers=True),
]




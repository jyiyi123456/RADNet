"""E0-3 smoke config on COCO_mini (right-click friendly)."""

from __future__ import annotations

import os

_base_ = [
    "../main/coco/rad_r50_to_r18_24e_corrected.py",
]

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

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=3, val_interval=1)

default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=1, save_best=None),
    logger=dict(type="LoggerHook", interval=10),
)

custom_hooks = [
    dict(type="GANKDEpochSyncHook"),
    dict(
        type="GANKDDynamicDiscriminatorHook",
        adjust_interval=40,
        ema_alpha=0.15,
        lr_min=1e-06,
        lr_max=5e-05,
        lambda_min=0.01,
        lambda_max=0.06,
        lr_step_up=1.05,
        lr_step_down=0.92,
        lambda_step_up=1.0,
        lambda_step_down=0.95,
        loss_low=0.25,
        loss_high=0.55,
        score_low=-0.05,
        score_high=0.12,
        status_interval=400,
    ),
    dict(
        type="FixedEpochCheckpointHook",
        epochs=[1],
        filename_tmpl="epoch_{epoch}_stage1.pth",
        save_optimizer=False,
        save_param_scheduler=False,
    ),
    dict(
        type="GANKDLambdaScheduleHook",
        stage1_epochs=1,
        stage2_epochs=1,
        stage3_warmup_epochs=1,
        distill_stage1=0.15,
        distill_stage2=0.60,
        distill_stage3_warmup=0.50,
        distill_stage3=0.35,
        distill_stage3_high=0.40,
        head_stage1=0.25,
        head_stage2=0.55,
        head_stage3_warmup=0.75,
        head_stage3=0.85,
        head_stage3_high=0.90,
        lambda_stage1=0.00,
        lambda_stage2=0.02,
        lambda_stage3_warmup=0.03,
        lambda_stage3=0.02,
        lambda_stage3_high=0.025,
        distill_drop=0.35,
        head_drop=0.60,
        lambda_drop=0.02,
        drop_patience=10,
        promote_patience=20,
        log_interval=20,
        score_drop_threshold=0.05,
        score_promote_threshold=0.05,
    ),
    dict(type="GANKDMultiStepLrHook", target="student", milestones=[2], gamma=0.1),
    dict(type="EMAHook", begin_epoch=2, momentum=5e-04, update_buffers=True),
]

model = dict(
    kd_cfg=dict(
        gan_warmup_epochs=1,
        head_distill_weight=0.85,
        lambda_distill=0.70,
        lambda_gan=0.02,
    )
)




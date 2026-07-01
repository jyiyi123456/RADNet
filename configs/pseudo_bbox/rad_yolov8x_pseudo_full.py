"""Main pseudo-box RAD experiment on COCO.

Training uses YOLOv8x-generated pseudo boxes instead of COCO train GT boxes.
Validation still uses official COCO val GT annotations, so AP/AP50/AP75 remain
real ground-truth metrics for the de-annotation simulation experiment.
"""

import os

_base_ = [
    "../main/coco/rad_r50_to_r18_12e.py",
]

data_root = os.environ.get("COCO_ROOT", "data/COCO").replace("\\", "/").rstrip("/") + "/"
pseudo_train_ann = os.environ.get(
    "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN",
    "data/COCO/annotations/instances_train2017_yolov8x_pseudo_thr0_40.json",
).replace("\\", "/")

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file=pseudo_train_ann,
        data_prefix=dict(img="train2017/"),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
    ),
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_val2017.json",
        data_prefix=dict(img="val2017/"),
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=data_root + "annotations/instances_val2017.json",
)
test_evaluator = val_evaluator

# Pseudo boxes are noisier than GT boxes, so the first pseudo-label run uses a
# slightly softer REM schedule while leaving the three-stage structure intact.
custom_hooks = [
    dict(type="GANKDEpochSyncHook"),
    dict(
        type="GANKDDynamicDiscriminatorHook",
        adjust_interval=600,
        ema_alpha=0.15,
        score_high=0.12,
        score_low=-0.05,
        loss_high=0.55,
        loss_low=0.25,
        lr_step_up=1.05,
        lr_step_down=0.92,
        lr_min=1e-06,
        lr_max=8e-05,
        lambda_step_up=1.0,
        lambda_step_down=0.95,
        lambda_min=0.03,
        lambda_max=0.12,
        status_interval=2400,
    ),
    dict(
        type="FixedEpochCheckpointHook",
        epochs=[4],
        filename_tmpl="epoch_{epoch}_stage1.pth",
        save_optimizer=False,
        save_param_scheduler=False,
    ),
    dict(
        type="GANKDLambdaScheduleHook",
        stage1_epochs=4,
        stage2_epochs=10,
        stage3_warmup_epochs=2,
        lambda_stage1=0.0,
        lambda_stage2=0.08,
        lambda_stage3_warmup=0.03,
        lambda_stage3=0.0,
        lambda_stage3_high=0.015,
        score_promote_threshold=0.05,
        score_drop_threshold=0.05,
        promote_patience=120,
        drop_patience=30,
        lambda_drop=0.015,
        log_interval=100,
        distill_stage1=0.0,
        distill_stage2=0.70,
        distill_stage3_warmup=0.55,
        distill_stage3=0.40,
        distill_stage3_high=0.50,
        distill_drop=0.25,
        head_stage1=0.3,
        head_stage2=0.7,
        head_stage3_warmup=0.9,
        head_stage3=1.0,
        head_stage3_high=1.1,
        head_drop=0.5,
    ),
    dict(type="EMAHook", begin_epoch=1, momentum=5e-04, update_buffers=True),
]

model = dict(
    kd_cfg=dict(
        lambda_gan=0.04,
        lambda_distill=0.70,
        head_distill_weight=0.90,
    ),
)


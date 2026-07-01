"""VOC0712 full GAN-KD config (12e)."""

from __future__ import annotations

import os

_base_ = ["./rad_r50_to_r18_24e.py"]

teacher_checkpoint = os.environ.get(
    "VOC_TEACHER_CHECKPOINT",
    "work_dirs/main/voc/teacher_12e/epoch_12.pth",
).replace("\\", "/")

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)

model = dict(kd_cfg=dict(teacher_checkpoint=teacher_checkpoint))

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

custom_hooks = [
    dict(type="GANKDEpochSyncHook"),
    dict(
        type="GANKDDynamicDiscriminatorHook",
        adjust_interval=600,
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
        status_interval=2400,
    ),
    dict(
        type="FixedEpochCheckpointHook",
        epochs=[3],
        filename_tmpl="epoch_{epoch}_stage1.pth",
        save_optimizer=False,
        save_param_scheduler=False,
    ),
    dict(
        type="GANKDLambdaScheduleHook",
        stage1_epochs=3,
        stage2_epochs=7,
        stage3_warmup_epochs=2,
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
        drop_patience=30,
        promote_patience=120,
        log_interval=100,
        score_drop_threshold=0.05,
        score_promote_threshold=0.05,
    ),
    dict(type="GANKDMultiStepLrHook", target="student", milestones=[7, 10], gamma=0.1),
    dict(type="EMAHook", begin_epoch=5, momentum=5e-04, update_buffers=True),
]

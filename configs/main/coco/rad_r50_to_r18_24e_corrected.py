"""E0-3 config (24e, single-GPU, conservative KD/GAN schedule)."""

_base_ = "./rad_r50_to_r18_12e.py"

auto_scale_lr = dict(base_batch_size=16, enable=False)
param_scheduler = []
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)

optim_wrapper = dict(
    constructor="GANKDOptimWrapperConstructor",
    discriminator=dict(
        type="OptimWrapper",
        optimizer=dict(type="Adam", lr=1e-05, betas=(0.5, 0.999), weight_decay=0.0),
        clip_grad=dict(max_norm=0.5, norm_type=2),
    ),
    student=dict(
        type="OptimWrapper",
        optimizer=dict(type="SGD", lr=0.0025, momentum=0.9, weight_decay=1e-4),
        clip_grad=dict(max_norm=5.0, norm_type=2),
    ),
)

# ----------------------------------------------------------------------
# Hooks
# ----------------------------------------------------------------------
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
        epochs=[6],
        filename_tmpl="epoch_{epoch}_stage1.pth",
        save_optimizer=False,
        save_param_scheduler=False,
    ),
    dict(
        type="GANKDLambdaScheduleHook",
        stage1_epochs=6,
        stage2_epochs=14,
        stage3_warmup_epochs=4,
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
    dict(type="GANKDMultiStepLrHook", target="student", milestones=[14, 20], gamma=0.1),
    dict(type="EMAHook", begin_epoch=10, momentum=5e-04, update_buffers=True),
]

model = dict(
    head_distill_loss=dict(
        bbox_level_weights=[1.1, 1.0, 0.95, 0.9, 0.9],
        bbox_weight=1.0,
        cls_level_weights=[1.2, 1.05, 1.0, 0.95, 0.95],
        cls_weight=1.3,
        num_classes=80,
        smooth_l1_beta=1.0 / 9.0,
        strides=(8, 16, 32, 64, 128),
        temperature=2.0,
        type="RetinaHeadDistillLoss",
    ),
    kd_cfg=dict(
        d_steps=1,
        g_steps=1,
        feature_align=dict(in_channels=256, out_channels=256, num_levels=5, type="FeatureAlign"),
        gan_levels=[2, 3, 4],
        gan_warmup_epochs=4,
        head_distill_weight=0.85,
        lambda_distill=0.70,
        lambda_gan=0.02,
        teacher_checkpoint="checkpoints/teacher/retinanet_r50_fpn_2x_coco.pth",
    ),
)

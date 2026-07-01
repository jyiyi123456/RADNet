"""VisDrone RAD ablation: disable GAN, keep REM feature and head distillation."""

_base_ = "./rad_r50_to_r18_12e.py"

custom_hooks = [
    dict(type="GANKDEpochSyncHook"),
    dict(
        type="GANKDLambdaScheduleHook",
        stage1_epochs=4,
        stage2_epochs=10,
        stage3_warmup_epochs=2,
        lambda_stage1=0.0,
        lambda_stage2=0.0,
        lambda_stage3_warmup=0.0,
        lambda_stage3=0.0,
        lambda_stage3_high=0.0,
        score_promote_threshold=0.05,
        score_drop_threshold=0.05,
        promote_patience=120,
        drop_patience=30,
        lambda_drop=0.0,
        log_interval=100,
        distill_stage1=0.0,
        distill_stage2=0.95,
        distill_stage3_warmup=0.70,
        distill_stage3=0.55,
        distill_stage3_high=0.65,
        distill_drop=0.35,
        head_stage1=0.3,
        head_stage2=0.8,
        head_stage3_warmup=1.0,
        head_stage3=1.2,
        head_stage3_high=1.3,
        head_drop=0.6,
    ),
    dict(type="EMAHook", begin_epoch=1, momentum=5e-04, update_buffers=True),
]

model = dict(
    # Use the base GAN-KD detector so lambda_gan=0 skips discriminator updates.
    type="GANKDDetector",
    kd_cfg=dict(
        lambda_gan=0.0,
        d_steps=0,
        g_steps=1,
    ),
)

work_dir = "work_dirs/main/visdrone/rad_no_gan_12e/seed0"

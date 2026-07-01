"""VisDrone RAD ablation: keep REM feature distillation, disable head distillation."""

_base_ = "./rad_r50_to_r18_12e.py"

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
        lambda_min=0.05,
        lambda_max=0.18,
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
        lambda_stage2=0.10,
        lambda_stage3_warmup=0.04,
        lambda_stage3=0.0,
        lambda_stage3_high=0.02,
        score_promote_threshold=0.05,
        score_drop_threshold=0.05,
        promote_patience=120,
        drop_patience=30,
        lambda_drop=0.02,
        log_interval=100,
        distill_stage1=0.0,
        distill_stage2=0.95,
        distill_stage3_warmup=0.70,
        distill_stage3=0.55,
        distill_stage3_high=0.65,
        distill_drop=0.35,
        head_stage1=0.0,
        head_stage2=0.0,
        head_stage3_warmup=0.0,
        head_stage3=0.0,
        head_stage3_high=0.0,
        head_drop=0.0,
    ),
    dict(type="EMAHook", begin_epoch=1, momentum=5e-04, update_buffers=True),
]

model = dict(
    head_distill_loss=None,
    kd_cfg=dict(head_distill_weight=0.0),
)

work_dir = "work_dirs/main/visdrone/rad_no_head_12e/seed0"

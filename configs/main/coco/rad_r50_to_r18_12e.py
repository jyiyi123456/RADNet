"""GAN-KD training config aligned to the official RetinaNet 1x baselines."""

import os

custom_imports = dict(
    imports=["mmdet_kd"],
    allow_failed_imports=False,
)
default_scope = "mmdet"
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="spawn", opencv_num_threads=0),
    dist_cfg=dict(backend="gloo"),
)

# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
data_root = os.environ.get("COCO_ROOT", "data/COCO").replace("\\", "/").rstrip("/") + "/"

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
    dict(
        type="LoadAnnotations",
        with_bbox=True,
    ),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        ann_file="annotations/instances_train2017.json",
        data_prefix=dict(img="train2017/"),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=6,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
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

# KD-specific custom hooks (restore warmup sync & dynamic GAN tuning)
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
        head_stage1=0.3,
        head_stage2=0.8,
        head_stage3_warmup=1.0,
        head_stage3=1.2,
        head_stage3_high=1.3,
        head_drop=0.6,
    ),
    dict(type="EMAHook", begin_epoch=1, momentum=5e-04, update_buffers=True),
]

# ----------------------------------------------------------------------
# Runtime / schedule
# ----------------------------------------------------------------------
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

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

param_scheduler = [
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=12,
        T_max=12,
        eta_min=5e-04,
        by_epoch=True,
    )
]

# Default optim wrappers; training_launcher may override this in formal KD runs.
optim_wrapper = dict(
    constructor="GANKDOptimWrapperConstructor",
    student=dict(
        type="OptimWrapper",
        optimizer=dict(
            type="SGD",
            lr=5e-3,
            momentum=0.9,
            weight_decay=1e-4,
        ),
        clip_grad=dict(max_norm=5.0, norm_type=2),
    ),
    discriminator=dict(
        type="OptimWrapper",
        optimizer=dict(
            type="Adam",
            lr=1e-5,
            betas=(0.5, 0.999),
            weight_decay=0.0,
        ),
        clip_grad=dict(max_norm=0.5, norm_type=2),
    ),
)

auto_scale_lr = dict(enable=False, base_batch_size=16)

# ----------------------------------------------------------------------
# Model (student + teacher + KD settings)
# ----------------------------------------------------------------------
model = dict(
    type="GANKDDetector",
    data_preprocessor=dict(
        type="DetDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    student=dict(
        type="RetinaNet",
        backbone=dict(
            type="ResNet",
            depth=18,
            num_stages=4,
            out_indices=(0, 1, 2, 3),
            frozen_stages=1,
            norm_cfg=dict(type="BN", requires_grad=True),
            norm_eval=True,
            style="pytorch",
            init_cfg=dict(
                type="Pretrained",
                checkpoint="checkpoints/student/resnet18_imagenet.pth",
                prefix="backbone.",
            ),
        ),
        neck=dict(
            type="FPN",
            in_channels=[64, 128, 256, 512],
            out_channels=256,
            start_level=1,
            add_extra_convs="on_input",
            num_outs=5,
        ),
        bbox_head=dict(
            type="RetinaHead",
            num_classes=80,
            in_channels=256,
            stacked_convs=4,
            feat_channels=256,
            anchor_generator=dict(
                type="AnchorGenerator",
                octave_base_scale=4,
                scales_per_octave=3,
                ratios=[0.5, 1.0, 2.0],
                strides=[8, 16, 32, 64, 128],
            ),
            bbox_coder=dict(
                type="DeltaXYWHBBoxCoder",
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[1.0, 1.0, 1.0, 1.0],
            ),
            loss_cls=dict(
                type="FocalLoss",
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=1.0,
            ),
            loss_bbox=dict(type="L1Loss", loss_weight=1.0),
        ),
        train_cfg=dict(
            assigner=dict(
                type="MaxIoUAssigner",
                pos_iou_thr=0.5,
                neg_iou_thr=0.4,
                min_pos_iou=0.0,
                ignore_iof_thr=-1,
            ),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        test_cfg=dict(
            nms_pre=1000,
            min_bbox_size=0,
            score_thr=0.05,
            nms=dict(type="nms", iou_threshold=0.5),
            max_per_img=100,
        ),
    ),
    teacher=dict(
        type="RetinaNet",
        backbone=dict(
            type="ResNet",
            depth=50,
            num_stages=4,
            out_indices=(0, 1, 2, 3),
            frozen_stages=1,
            norm_cfg=dict(type="BN", requires_grad=True),
            norm_eval=True,
            style="pytorch",
            init_cfg=dict(
                type="Pretrained",
                checkpoint="checkpoints/teacher/resnet50_imagenet.pth",
                prefix="backbone.",
            ),
        ),
        neck=dict(
            type="FPN",
            in_channels=[256, 512, 1024, 2048],
            out_channels=256,
            start_level=1,
            add_extra_convs="on_input",
            num_outs=5,
        ),
        bbox_head=dict(
            type="RetinaHead",
            num_classes=80,
            in_channels=256,
            stacked_convs=4,
            feat_channels=256,
            anchor_generator=dict(
                type="AnchorGenerator",
                octave_base_scale=4,
                scales_per_octave=3,
                ratios=[0.5, 1.0, 2.0],
                strides=[8, 16, 32, 64, 128],
            ),
            bbox_coder=dict(
                type="DeltaXYWHBBoxCoder",
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[1.0, 1.0, 1.0, 1.0],
            ),
            loss_cls=dict(
                type="FocalLoss",
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=1.0,
            ),
            loss_bbox=dict(type="L1Loss", loss_weight=1.0),
        ),
        train_cfg=dict(
            assigner=dict(
                type="MaxIoUAssigner",
                pos_iou_thr=0.5,
                neg_iou_thr=0.4,
                min_pos_iou=0.0,
                ignore_iof_thr=-1,
            ),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        test_cfg=dict(
            nms_pre=1000,
            min_bbox_size=0,
            score_thr=0.05,
            nms=dict(type="nms", iou_threshold=0.5),
            max_per_img=100,
        ),
    ),
    discriminator=dict(
        type="FPNDiscriminator",
        in_channels=256,
        spectral_norm=True,
        norm_type="instance",
        selected_levels=[2, 3, 4],
    ),
    gan_loss=dict(type="HingeGANLoss", loss_weight=1.0, level_weights=[0.4, 0.35, 0.25]),
    distill_loss=dict(
        type="WeightedFeatureDistillLoss",
        strides=[8, 16, 32, 64, 128],
        alpha_min=0.90,
        alpha_max=1.35,
        alpha_tau=4096.0,
        level_scale_gamma=0.6,
        beta_ratio=0.30,
        beta_min_radius=2,
        beta_max_radius=12,
        beta_sigma_ratio=0.55,
        lambda_weight=0.05,
        bg_lambda_min=0.02,
        bg_lambda_max=0.08,
        bg_gamma=80.0,
        small_object_threshold=32 * 32,
        normalize_masks=True,
        stats_topk_ratio=0.1,
    ),
    head_distill_loss=dict(
        type="RetinaHeadDistillLoss",
        num_classes=80,
        cls_weight=1.3,
        bbox_weight=0.5,
        temperature=2.0,
        smooth_l1_beta=1.0 / 9,
        strides=(8, 16, 32, 64, 128),
        cls_level_weights=[1.20, 1.05, 1.0, 0.95, 0.95],
        bbox_level_weights=[1.10, 1.0, 0.95, 0.9, 0.9],
    ),
    kd_cfg=dict(
        d_steps=1,
        g_steps=2,
        lambda_gan=0.05,
        lambda_distill=0.9,
        gan_levels=[2, 3, 4],
        gan_warmup_epochs=3,
        head_distill_weight=1.0,
        feature_align=dict(type="FeatureAlign", in_channels=256, out_channels=256, num_levels=5),
        teacher_checkpoint="checkpoints/teacher/retinanet_r50_fpn_2x_coco.pth",
    ),
)




"""GAN-KD config that swaps the student with RetinaNet-ShuffleNetV2 1.0x."""

_base_ = ["../coco/rad_r50_to_r18_12e.py"]

model = dict(
    student=dict(
        _delete_=True,
        type="RetinaNet",
        backbone=dict(
            type="ShuffleNetV2",
            widen_factor=1.0,
            out_indices=(0, 1, 2),
            frozen_stages=0,
            init_cfg=dict(
                type="Pretrained",
                checkpoint="checkpoints/student/shufflenet_v2.pth",
                prefix="backbone.",
            ),
        ),
        neck=dict(
            type="FPN",
            in_channels=[116, 232, 464],
            out_channels=256,
            start_level=0,
            add_extra_convs="on_output",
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
    distill_loss=dict(strides=[8, 16, 32, 64, 128]),
    head_distill_loss=dict(strides=(8, 16, 32, 64, 128)),
)

optim_wrapper = dict(
    constructor="GANKDOptimWrapperConstructor",
    student=dict(
        type="OptimWrapper",
        optimizer=dict(type="SGD", lr=0.0025, momentum=0.9, weight_decay=0.0001),
        clip_grad=dict(max_norm=5.0, norm_type=2),
    ),
    discriminator=dict(
        type="OptimWrapper",
        optimizer=dict(type="Adam", lr=1e-5, betas=(0.5, 0.999), weight_decay=0.0),
        clip_grad=dict(max_norm=0.5, norm_type=2),
    ),
)

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)
param_scheduler = [
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=24,
        T_max=24,
        eta_min=5e-04,
        by_epoch=True,
    )
]

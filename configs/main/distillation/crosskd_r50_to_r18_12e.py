"""Controlled CrossKD comparison: RetinaNet R50 -> R18, COCO, 12 epochs."""

_base_ = "./_common_12e.py"

DATA_PREPROCESSOR = dict(
    type="DetDataPreprocessor",
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_size_divisor=32,
)


def build_retinanet(depth, checkpoint):
    in_channels = [64, 128, 256, 512] if depth == 18 else [256, 512, 1024, 2048]
    return dict(
        type="RetinaNet",
        data_preprocessor=DATA_PREPROCESSOR,
        backbone=dict(
            type="ResNet", depth=depth, num_stages=4, out_indices=(0, 1, 2, 3),
            frozen_stages=1, norm_cfg=dict(type="BN", requires_grad=True),
            norm_eval=True, style="pytorch",
            init_cfg=dict(type="Pretrained", checkpoint=checkpoint, prefix="backbone."),
        ),
        neck=dict(
            type="FPN", in_channels=in_channels, out_channels=256, start_level=1,
            add_extra_convs="on_input", num_outs=5,
        ),
        bbox_head=dict(
            type="RetinaHead", num_classes=80, in_channels=256, stacked_convs=4,
            feat_channels=256,
            anchor_generator=dict(
                type="AnchorGenerator", octave_base_scale=4, scales_per_octave=3,
                ratios=[0.5, 1.0, 2.0], strides=[8, 16, 32, 64, 128],
            ),
            bbox_coder=dict(
                type="DeltaXYWHBBoxCoder", target_means=[0.0] * 4,
                target_stds=[1.0] * 4,
            ),
            loss_cls=dict(
                type="FocalLoss", use_sigmoid=True, gamma=2.0, alpha=0.25,
                loss_weight=1.0,
            ),
            loss_bbox=dict(type="L1Loss", loss_weight=1.0),
        ),
        train_cfg=dict(
            assigner=dict(
                type="MaxIoUAssigner", pos_iou_thr=0.5, neg_iou_thr=0.4,
                min_pos_iou=0.0, ignore_iof_thr=-1,
            ),
            allowed_border=-1, pos_weight=-1, debug=False,
        ),
        test_cfg=dict(
            nms_pre=1000, min_bbox_size=0, score_thr=0.05,
            nms=dict(type="nms", iou_threshold=0.5), max_per_img=100,
        ),
    )


student = build_retinanet(18, "checkpoints/student/resnet18_imagenet.pth")
teacher = build_retinanet(50, "checkpoints/teacher/resnet50_imagenet.pth")

model = dict(
    type="CrossKDRetinaNet",
    data_preprocessor=DATA_PREPROCESSOR,
    backbone=student["backbone"],
    neck=student["neck"],
    bbox_head=student["bbox_head"],
    train_cfg=student["train_cfg"],
    test_cfg=student["test_cfg"],
    teacher=teacher,
    teacher_checkpoint="checkpoints/teacher/retinanet_r50_fpn_2x_coco.pth",
    reused_teacher_head_idx=3,
    cls_kd_weight=1.0,
    reg_kd_weight=1.0,
)

work_dir = "work_dirs/main/distillation/crosskd_r50_to_r18_12e"

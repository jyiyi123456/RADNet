_base_ = [
    "../../_base_/models/retinanet_shufflev2_fpn.py",
    "../../_base_/datasets/coco_detection.py",
    "../../_base_/schedules/schedule_1x.py",
    "../../_base_/default_runtime.py",
]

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

# ShuffleNetV2 对学习率较敏感，这里下调基础 lr 以避免初期梯度爆炸
optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=0.0025, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)

# 将调度改为余弦退火，保持 12 epoch 计划
param_scheduler = [
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=24,
        T_max=24,
        eta_min=5e-4,
        by_epoch=True,
    )
]

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)

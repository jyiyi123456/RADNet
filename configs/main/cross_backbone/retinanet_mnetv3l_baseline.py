_base_ = [
    "../../_base_/models/retinanet_mnetv3l_fpn.py",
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

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=0.005, momentum=0.9, weight_decay=0.0001),
)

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

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)

"""Shared COCO runtime for controlled 12-epoch KD comparisons."""

_base_ = [
    "../../_base_/datasets/coco_detection.py",
    "../../_base_/default_runtime.py",
]

custom_imports = dict(imports=["mmdet_kd"], allow_failed_imports=False)
default_scope = "mmdet"

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="spawn", opencv_num_threads=0),
    dist_cfg=dict(backend="gloo"),
)

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=5e-3, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)
param_scheduler = [
    dict(
        type="CosineAnnealingLR",
        begin=0,
        end=12,
        T_max=12,
        eta_min=5e-4,
        by_epoch=True,
    )
]
auto_scale_lr = dict(enable=False, base_batch_size=16)

custom_hooks = [
    dict(type="EMAHook", begin_epoch=1, momentum=5e-4, update_buffers=True),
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

"""One-epoch smoke test for VisDrone RetinaNet-R50 teacher 24e config."""

_base_ = "../../main/visdrone/retinanet_r50_teacher_24e.py"

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=99)
train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=8),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=4),
)
test_dataloader = val_dataloader

param_scheduler = [
    dict(
        type="LinearLR",
        begin=0,
        end=10,
        start_factor=0.1,
        by_epoch=False,
    ),
]

default_hooks = dict(
    logger=dict(type="LoggerHook", interval=1),
    checkpoint=dict(
        _delete_=True,
        type="CheckpointHook",
        interval=1,
        max_keep_ckpts=1,
        save_best=None,
    ),
)

work_dir = "work_dirs/main/visdrone/smoke/teacher_24e/seed0"

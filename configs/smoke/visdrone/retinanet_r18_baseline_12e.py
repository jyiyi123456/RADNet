"""One-epoch smoke test for VisDrone RetinaNet-R18 baseline."""

_base_ = "../../main/visdrone/retinanet_r18_baseline_12e.py"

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

work_dir = "work_dirs/main/visdrone/smoke/baseline_12e/seed0"

"""One-epoch, eight-batch smoke test for RAD_2 on COCO_mini."""

import os

_base_ = "../main/coco/rad2_r50_to_r18_12e.py"

data_root = (
    os.environ.get("COCO_MINI_ROOT", "data/COCO_mini")
    .replace("\\", "/")
    .rstrip("/")
    + "/"
)

# The smoke test validates the training loop only.  A larger interval avoids a
# misleading empty-prediction COCO warning after just eight optimization steps.
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=99)
train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(data_root=data_root, indices=8),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(data_root=data_root, indices=4),
)
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=data_root + "annotations/instances_val2017.json")
test_evaluator = val_evaluator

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
custom_hooks = [dict(type="GANKDEpochSyncHook")]
work_dir = "work_dirs/main/RAD_2/smoke/seed0"


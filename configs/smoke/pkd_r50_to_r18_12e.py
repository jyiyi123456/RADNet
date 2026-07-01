"""One-epoch, eight-image smoke test for PKD."""

import os

_base_ = "../main/distillation/pkd_r50_to_r18_12e.py"
data_root = os.environ.get("COCO_MINI_ROOT", "data/COCO_mini").replace("\\", "/").rstrip("/") + "/"
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=1)
train_dataloader = dict(
    batch_size=1, num_workers=0, persistent_workers=False,
    dataset=dict(data_root=data_root, indices=8),
)
val_dataloader = dict(
    batch_size=1, num_workers=0, persistent_workers=False,
    dataset=dict(data_root=data_root, indices=4),
)
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=data_root + "annotations/instances_val2017.json")
test_evaluator = val_evaluator
custom_hooks = []
work_dir = "work_dirs/smoke/pkd"


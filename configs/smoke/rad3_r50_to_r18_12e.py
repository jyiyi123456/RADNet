"""One-epoch, eight-batch smoke test for RAD_3."""

import json as _json
import os as _os

_base_ = "../main/coco/rad3_r50_to_r18_12e.py"

PSEUDO_THRESHOLD = _os.environ.get("RAD3_PSEUDO_THRESHOLD", "0_40")
_search_roots = []
_search_root = _os.path.abspath(_os.getcwd())
while True:
    _search_roots.append(_search_root)
    _parent = _os.path.dirname(_search_root)
    if _parent == _search_root:
        break
    _search_root = _parent
_dataset_paths_file = next(
    (
        _os.path.join(root, "dataset_paths.json")
        for root in _search_roots
        if _os.path.isfile(_os.path.join(root, "dataset_paths.json"))
    ),
    None,
)
if _dataset_paths_file is None:
    raise FileNotFoundError(
        "Cannot locate dataset_paths.json from the current working directory."
    )
with open(_dataset_paths_file, "r", encoding="utf-8") as _dataset_paths_stream:
    _dataset_paths = _json.load(_dataset_paths_stream)
del _dataset_paths_stream

_pseudo_key = f"coco_smoke_yolov8x_pseudo_train_ann_thr{PSEUDO_THRESHOLD}"
if _pseudo_key not in _dataset_paths:
    raise KeyError(
        f"Missing '{_pseudo_key}' in {_dataset_paths_file}. "
        f"Available keys: {sorted(_dataset_paths)}"
    )

data_root = str(_dataset_paths["coco_smoke_root"]).replace("\\", "/").rstrip("/") + "/"
pseudo_train_ann = str(_dataset_paths[_pseudo_key]).replace("\\", "/")

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=99)
train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        data_root=data_root,
        ann_file=pseudo_train_ann,
        indices=8,
    ),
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
work_dir = "work_dirs/main/RAD_3/smoke/seed0"

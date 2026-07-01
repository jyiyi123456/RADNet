"""RAD_3: RAD_2 training with YOLOv8x pseudo annotations replacing train GT."""

import json as _json
import os as _os

_base_ = "./rad2_r50_to_r18_12e.py"

custom_imports = dict(
    imports=[
        "mmdet_kd",
        "mmdet_kd.models.detectors.rad3_detector",
    ],
    allow_failed_imports=False,
)

# Select one of: "0_25", "0_40", "0_60".
PSEUDO_THRESHOLD = _os.environ.get("RAD3_PSEUDO_THRESHOLD", "0_40")
backend_args = None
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

_pseudo_key = f"coco_full_yolov8x_pseudo_train_ann_thr{PSEUDO_THRESHOLD}"
if _pseudo_key not in _dataset_paths:
    raise KeyError(
        f"Missing '{_pseudo_key}' in {_dataset_paths_file}. "
        f"Available keys: {sorted(_dataset_paths)}"
    )
pseudo_train_ann = str(_dataset_paths[_pseudo_key]).replace("\\", "/")

train_dataloader = dict(
    dataset=dict(
        type="CocoDataset",
        # The complete training annotation is replaced by YOLOv8x pseudo GT.
        ann_file=pseudo_train_ann,
    ),
)

model = dict(type="RAD3Detector")

work_dir = "work_dirs/main/RAD_3/full/seed0"

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATHS_FILE = PROJECT_ROOT / "dataset_paths.json"

DEFAULT_DATASET_PATHS = {
    "coco_full_root": "data/COCO",
    "coco_subset_root": "data/COCO_subset_20k",
    "coco_smoke_root": "data/COCO_mini",
    "voc_root": "data/VOCdevkit",
    "visdrone_root": "data/VisDrone2019",
    "visdrone_train_ann": "data/VisDrone2019/VisDrone2019-DET-train/annotations/train.json",
    "visdrone_val_ann": "data/VisDrone2019/VisDrone2019-DET-val/annotations/val.json",
    "visdrone_yolov8x_pseudo_train_ann": "data/VisDrone2019/VisDrone2019-DET-train/annotations/train_yolov8x_pseudo_thr0_40.json",
    "visdrone_yolov8x_pseudo_train_ann_thr0_25": "data/VisDrone2019/VisDrone2019-DET-train/annotations/train_yolov8x_pseudo_thr0_25.json",
    "visdrone_yolov8x_pseudo_train_ann_thr0_40": "data/VisDrone2019/VisDrone2019-DET-train/annotations/train_yolov8x_pseudo_thr0_40.json",
    "visdrone_yolov8x_pseudo_train_ann_thr0_60": "data/VisDrone2019/VisDrone2019-DET-train/annotations/train_yolov8x_pseudo_thr0_60.json",
    "yolov8x_coco_weights": str(PROJECT_ROOT / "checkpoints" / "teacher" / "yolov8x.pt"),
    "coco_full_yolov8x_pseudo_train_ann": "data/COCO/annotations/instances_train2017_yolov8x_pseudo_thr0_40.json",
    "coco_full_yolov8x_pseudo_train_ann_thr0_25": "data/COCO/annotations/instances_train2017_yolov8x_pseudo_thr0_25.json",
    "coco_full_yolov8x_pseudo_train_ann_thr0_40": "data/COCO/annotations/instances_train2017_yolov8x_pseudo_thr0_40.json",
    "coco_full_yolov8x_pseudo_train_ann_thr0_60": "data/COCO/annotations/instances_train2017_yolov8x_pseudo_thr0_60.json",
    "coco_smoke_yolov8x_pseudo_train_ann": "data/COCO_mini/annotations/instances_train2017_yolov8x_pseudo_thr0_40.json",
    "coco_smoke_yolov8x_pseudo_train_ann_thr0_25": "data/COCO_mini/annotations/instances_train2017_yolov8x_pseudo_thr0_25.json",
    "coco_smoke_yolov8x_pseudo_train_ann_thr0_40": "data/COCO_mini/annotations/instances_train2017_yolov8x_pseudo_thr0_40.json",
    "coco_smoke_yolov8x_pseudo_train_ann_thr0_60": "data/COCO_mini/annotations/instances_train2017_yolov8x_pseudo_thr0_60.json",
}

ENV_OVERRIDES = {
    "coco_full_root": "COCO_ROOT",
    "coco_subset_root": "COCO_SUBSET_ROOT",
    "coco_smoke_root": "COCO_MINI_ROOT",
    "voc_root": "VOC_ROOT",
    "visdrone_root": "VISDRONE_ROOT",
    "visdrone_train_ann": "VISDRONE_TRAIN_ANN",
    "visdrone_val_ann": "VISDRONE_VAL_ANN",
    "visdrone_yolov8x_pseudo_train_ann": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN",
    "visdrone_yolov8x_pseudo_train_ann_thr0_25": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_25",
    "visdrone_yolov8x_pseudo_train_ann_thr0_40": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_40",
    "visdrone_yolov8x_pseudo_train_ann_thr0_60": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_60",
    "yolov8x_coco_weights": "YOLOV8X_COCO_WEIGHTS",
    "coco_full_yolov8x_pseudo_train_ann": "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN",
    "coco_smoke_yolov8x_pseudo_train_ann": "COCO_SMOKE_YOLOV8X_PSEUDO_TRAIN_ANN",
    "coco_full_yolov8x_pseudo_train_ann_thr0_25": "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_25",
    "coco_full_yolov8x_pseudo_train_ann_thr0_40": "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_40",
    "coco_full_yolov8x_pseudo_train_ann_thr0_60": "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_60",
    "coco_smoke_yolov8x_pseudo_train_ann_thr0_25": "COCO_SMOKE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_25",
    "coco_smoke_yolov8x_pseudo_train_ann_thr0_40": "COCO_SMOKE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_40",
    "coco_smoke_yolov8x_pseudo_train_ann_thr0_60": "COCO_SMOKE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_60",
}


def _load_paths() -> dict[str, Any]:
    paths = dict(DEFAULT_DATASET_PATHS)
    if DATASET_PATHS_FILE.is_file():
        with DATASET_PATHS_FILE.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise TypeError(f"{DATASET_PATHS_FILE} must contain a JSON object.")
        paths.update({k: v for k, v in loaded.items() if v is not None})
    for key, env_name in ENV_OVERRIDES.items():
        env_value = os.environ.get(env_name)
        if env_value:
            paths[key] = env_value
    return paths


def _normalize_root(path_value: str | os.PathLike[str], *, trailing_slash: bool = True) -> str:
    path = Path(path_value).expanduser()
    text = path.as_posix()
    if trailing_slash and not text.endswith("/"):
        text += "/"
    return text


def get_dataset_root(name: str, *, trailing_slash: bool = True) -> str:
    paths = _load_paths()
    if name not in paths:
        available = ", ".join(sorted(paths))
        raise KeyError(f"Unknown dataset root '{name}'. Available keys: {available}")
    return _normalize_root(paths[name], trailing_slash=trailing_slash)


def get_dataset_path(name: str) -> str:
    paths = _load_paths()
    if name not in paths:
        available = ", ".join(sorted(paths))
        raise KeyError(f"Unknown dataset path '{name}'. Available keys: {available}")
    return Path(paths[name]).expanduser().as_posix()


def get_coco_root(*, trailing_slash: bool = True) -> str:
    return get_dataset_root("coco_full_root", trailing_slash=trailing_slash)


def get_coco_subset_root(*, trailing_slash: bool = True) -> str:
    return get_dataset_root("coco_subset_root", trailing_slash=trailing_slash)


def get_coco_smoke_root(*, trailing_slash: bool = True) -> str:
    return get_dataset_root("coco_smoke_root", trailing_slash=trailing_slash)


def get_voc_root(*, trailing_slash: bool = True) -> str:
    return get_dataset_root("voc_root", trailing_slash=trailing_slash)


def get_visdrone_root(*, trailing_slash: bool = True) -> str:
    return get_dataset_root("visdrone_root", trailing_slash=trailing_slash)


def get_yolov8x_coco_weights() -> str:
    return get_dataset_path("yolov8x_coco_weights")


def get_coco_yolov8x_pseudo_train_ann() -> str:
    return get_dataset_path("coco_full_yolov8x_pseudo_train_ann")


def get_coco_smoke_yolov8x_pseudo_train_ann() -> str:
    return get_dataset_path("coco_smoke_yolov8x_pseudo_train_ann")


def get_coco_yolov8x_pseudo_train_ann_thr0_25() -> str:
    return get_dataset_path("coco_full_yolov8x_pseudo_train_ann_thr0_25")


def get_coco_yolov8x_pseudo_train_ann_thr0_40() -> str:
    return get_dataset_path("coco_full_yolov8x_pseudo_train_ann_thr0_40")


def get_coco_yolov8x_pseudo_train_ann_thr0_60() -> str:
    return get_dataset_path("coco_full_yolov8x_pseudo_train_ann_thr0_60")


def get_coco_smoke_yolov8x_pseudo_train_ann_thr0_25() -> str:
    return get_dataset_path("coco_smoke_yolov8x_pseudo_train_ann_thr0_25")


def get_coco_smoke_yolov8x_pseudo_train_ann_thr0_40() -> str:
    return get_dataset_path("coco_smoke_yolov8x_pseudo_train_ann_thr0_40")


def get_coco_smoke_yolov8x_pseudo_train_ann_thr0_60() -> str:
    return get_dataset_path("coco_smoke_yolov8x_pseudo_train_ann_thr0_60")


def get_visdrone_train_ann() -> str:
    return get_dataset_path("visdrone_train_ann")


def get_visdrone_val_ann() -> str:
    return get_dataset_path("visdrone_val_ann")


def get_visdrone_yolov8x_pseudo_train_ann() -> str:
    return get_dataset_path("visdrone_yolov8x_pseudo_train_ann")


def get_visdrone_yolov8x_pseudo_train_ann_thr0_25() -> str:
    return get_dataset_path("visdrone_yolov8x_pseudo_train_ann_thr0_25")


def get_visdrone_yolov8x_pseudo_train_ann_thr0_40() -> str:
    return get_dataset_path("visdrone_yolov8x_pseudo_train_ann_thr0_40")


def get_visdrone_yolov8x_pseudo_train_ann_thr0_60() -> str:
    return get_dataset_path("visdrone_yolov8x_pseudo_train_ann_thr0_60")


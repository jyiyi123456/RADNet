#!/usr/bin/env python
"""Evaluation script for RetinaNet and GAN-KD models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner

from mmdet.utils import register_all_modules


def apply_dataset_path_defaults() -> None:
    config_path = Path(__file__).resolve().parents[1] / "dataset_paths.json"
    if not config_path.is_file():
        return
    paths = json.loads(config_path.read_text(encoding="utf-8"))
    mapping = {
        "coco_full_root": "COCO_ROOT",
        "coco_subset_root": "COCO_SUBSET_ROOT",
        "coco_smoke_root": "COCO_MINI_ROOT",
        "voc_root": "VOC_ROOT",
        "coco_full_yolov8x_pseudo_train_ann": "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN",
        "coco_smoke_yolov8x_pseudo_train_ann": "COCO_SMOKE_YOLOV8X_PSEUDO_TRAIN_ANN",
    }
    for key, env_name in mapping.items():
        if paths.get(key):
            os.environ.setdefault(env_name, str(paths[key]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained detector.")
    parser.add_argument("config", help="Configuration file path.")
    parser.add_argument("checkpoint", help="Checkpoint file to evaluate.")
    parser.add_argument("--work-dir", help="Directory for evaluation outputs.")
    parser.add_argument("--out", help="Optional path to save raw predictions.")
    return parser.parse_args()


def main(parsed_args: argparse.Namespace | None = None) -> None:
    args = parsed_args or parse_args()
    apply_dataset_path_defaults()
    cfg = Config.fromfile(args.config)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif not cfg.get("work_dir", None):
        cfg.work_dir = str(Path(args.checkpoint).resolve().parent)
    cfg.load_from = os.path.abspath(args.checkpoint)
    cfg.resume = False

    if args.out is not None:
        cfg.setdefault("test_cfg", {})
        cfg.test_cfg.setdefault("out", args.out)

    register_all_modules(init_default_scope=True)

    runner = Runner.from_cfg(cfg)
    runner.test()


if __name__ == "__main__":
    main()

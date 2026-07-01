#!/usr/bin/env python
"""Generic training entry point wrapping MMEngine's Runner."""

from __future__ import annotations

import argparse
import json
import locale
import os
import platform
import subprocess
from pathlib import Path

from mmengine.config import Config, ConfigDict
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings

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
        "visdrone_root": "VISDRONE_ROOT",
        "visdrone_val_ann": "VISDRONE_VAL_ANN",
        "visdrone_yolov8x_pseudo_train_ann": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN",
        "visdrone_yolov8x_pseudo_train_ann_thr0_25": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_25",
        "visdrone_yolov8x_pseudo_train_ann_thr0_40": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_40",
        "visdrone_yolov8x_pseudo_train_ann_thr0_60": "VISDRONE_YOLOV8X_PSEUDO_TRAIN_ANN_THR0_60",
        "yolov8x_coco_weights": "YOLOV8X_COCO_WEIGHTS",
        "coco_full_yolov8x_pseudo_train_ann": "COCO_FULL_YOLOV8X_PSEUDO_TRAIN_ANN",
        "coco_smoke_yolov8x_pseudo_train_ann": "COCO_SMOKE_YOLOV8X_PSEUDO_TRAIN_ANN",
    }
    for key, env_name in mapping.items():
        if paths.get(key):
            os.environ.setdefault(env_name, str(paths[key]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RetinaNet-based detectors.")
    parser.add_argument("config", help="Path to the training configuration file.")
    parser.add_argument("--work-dir", help="Override the working directory.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint (or from --resume-from when provided).",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to the checkpoint to resume from."
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    return parser.parse_args()


def apply_windows_runtime_compat(cfg: Config) -> None:
    """Patch runtime settings that are not supported on native Windows."""
    if not platform.system().lower().startswith("win"):
        return
    cfg.setdefault("env_cfg", ConfigDict())
    cfg.env_cfg.setdefault("mp_cfg", ConfigDict())
    cfg.env_cfg.mp_cfg["mp_start_method"] = "spawn"
    cfg.env_cfg.mp_cfg.setdefault("opencv_num_threads", 0)
    cfg.env_cfg.setdefault("dist_cfg", ConfigDict())
    if cfg.env_cfg.dist_cfg.get("backend", "").lower() == "nccl":
        cfg.env_cfg.dist_cfg["backend"] = "gloo"


def patch_mmengine_windows_compiler_encoding() -> None:
    """Decode localized MSVC output correctly when Python UTF-8 mode is on.

    MMEngine 0.8 obtains the compiler banner through ``cl.exe`` and decodes it
    using ``os.device_encoding(sys.stdout.fileno())``. IDE consoles commonly
    report UTF-8 here even though the Chinese MSVC process writes GBK bytes,
    which raises ``UnicodeDecodeError`` before the runner is constructed.
    """
    if not platform.system().lower().startswith("win"):
        return

    import mmengine.runner.runner as runner_module

    if getattr(runner_module.collect_env, "_radnet_gbk_compatible", False):
        return

    original_collect_env = runner_module.collect_env

    def collect_env_gbk_compatible():
        original_device_encoding = os.device_encoding
        original_preferred_encoding = locale.getpreferredencoding
        original_check_output = subprocess.check_output

        def check_output_compatible(command, *args, **kwargs):
            command_text = str(command).lower()
            if "cl.exe" in command_text or command_text.strip().endswith("\\cl"):
                # The compiler banner is diagnostic-only. Returning a stable
                # ASCII label avoids decoding localized OEM/ANSI byte streams.
                return b"Microsoft Visual C++ compiler (localized banner omitted)\n"
            return original_check_output(command, *args, **kwargs)

        try:
            os.device_encoding = lambda _fd: "utf-8"
            locale.getpreferredencoding = lambda _do_setlocale=True: "utf-8"
            subprocess.check_output = check_output_compatible
            return original_collect_env()
        finally:
            os.device_encoding = original_device_encoding
            locale.getpreferredencoding = original_preferred_encoding
            subprocess.check_output = original_check_output

    collect_env_gbk_compatible._radnet_gbk_compatible = True
    runner_module.collect_env = collect_env_gbk_compatible


def main() -> None:
    args = parse_args()
    apply_dataset_path_defaults()
    cfg = Config.fromfile(args.config)
    if cfg.get("custom_imports", None):
        import_modules_from_strings(**cfg.custom_imports)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    cfg.resume = args.resume or args.resume_from is not None
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.seed is not None:
        cfg.seed = args.seed
        cfg.setdefault("randomness", ConfigDict(seed=args.seed, deterministic=False, diff_rank_seed=True))
    apply_windows_runtime_compat(cfg)
    patch_mmengine_windows_compiler_encoding()

    os.makedirs(cfg.work_dir, exist_ok=True)

    register_all_modules(init_default_scope=True)

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    main()

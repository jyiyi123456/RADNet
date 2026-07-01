"""Register MMPretrain backbones in the MMDetection model registry."""

from __future__ import annotations

import sys
from pathlib import Path

DEPS_DIR = Path(__file__).resolve().parents[1] / "deps"
if DEPS_DIR.is_dir():
    deps_path = str(DEPS_DIR)
    if deps_path not in sys.path:
        sys.path.insert(0, deps_path)

from mmpretrain.registry import MODELS as MMP_MODELS  # type: ignore  # noqa: E402
from mmdet.registry import MODELS as MMDET_MODELS  # noqa: E402

for name, module in MMP_MODELS.module_dict.items():
    if name not in MMDET_MODELS.module_dict:
        MMDET_MODELS.register_module(name=name, module=module, force=True)

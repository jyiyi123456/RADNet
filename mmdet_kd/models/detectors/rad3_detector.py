"""RAD_3 detector: RAD_2 training using pseudo labels for all train losses."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict

from mmengine.optim import OptimWrapper, OptimWrapperDict

from mmdet.registry import MODELS

from .rad2_detector import RAD2Detector


@MODELS.register_module()
class RAD3Detector(RAD2Detector):
    """Keep RAD_2 optimization unchanged and expose RAD_3 log names.

    The full pseudo-label replacement is configured at dataset level. Thus
    every loss reading ``gt_instances`` receives YOLOv8x pseudo annotations.
    """

    def train_step(
        self,
        data: Dict,
        optim_wrapper: OptimWrapper | OptimWrapperDict,
    ) -> OrderedDict:
        outputs = super().train_step(data, optim_wrapper)
        outputs["rad3_discriminator_updates_per_batch"] = outputs.pop(
            "rad2_discriminator_updates_per_batch"
        )
        outputs["rad3_student_updates_per_batch"] = outputs.pop(
            "rad2_student_updates_per_batch"
        )
        return outputs

"""Custom training hooks for GAN-KD."""

from .dynamic_disc_hook import GANKDDynamicDiscriminatorHook
from .epoch_sync_hook import GANKDEpochSyncHook
from .fixed_epoch_ckpt_hook import FixedEpochCheckpointHook
from .lambda_schedule_hook import GANKDLambdaScheduleHook
from .multistep_lr_hook import GANKDMultiStepLrHook

__all__ = [
    "GANKDDynamicDiscriminatorHook",
    "GANKDEpochSyncHook",
    "FixedEpochCheckpointHook",
    "GANKDLambdaScheduleHook",
    "GANKDMultiStepLrHook",
]

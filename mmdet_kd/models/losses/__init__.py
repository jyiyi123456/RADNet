"""Custom loss functions for GAN KD training."""

from .gan_loss import HingeGANLoss  # noqa: F401
from .feature_distill_loss import FeatureDistillLoss  # noqa: F401
from .fgd_loss import FGDLoss  # noqa: F401
from .head_distill_loss import RetinaHeadDistillLoss  # noqa: F401
from .pkd_loss import PKDFeatureLoss  # noqa: F401
from .weighted_distill_loss import WeightedFeatureDistillLoss  # noqa: F401

__all__ = [
    "FeatureDistillLoss",
    "FGDLoss",
    "HingeGANLoss",
    "PKDFeatureLoss",
    "RetinaHeadDistillLoss",
    "WeightedFeatureDistillLoss",
]

"""RetinaNet GAN-KD project extension package.

This package extends MMDetection with custom knowledge distillation
components including detectors, discriminators, loss functions,
and training utilities.
"""

from . import distillation, hooks, models, optimizers  # noqa: F401

__all__ = ["distillation", "hooks", "models", "optimizers"]

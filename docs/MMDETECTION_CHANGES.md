# MMDetection Extension Notes

RADNet is implemented as an extension package on top of MMDetection 3.1.0. The original MMDetection source tree is not vendored into this repository.

## Added Package

`mmdet_kd/` is imported through config `custom_imports` and registers additional detectors, losses, discriminators, hooks, and utilities.

## Main Components

- `mmdet_kd/models/detectors/base_kd_detector.py`: base teacher-student detector wrapper.
- `mmdet_kd/models/detectors/gan_kd_detector.py`: RAD-style detector wrapper coordinating feature, adversarial semantic, and head-level distillation.
- `mmdet_kd/models/detectors/rad2_detector.py` and `rad3_detector.py`: RAD variants used by experiment configs.
- `mmdet_kd/models/losses/weighted_distill_loss.py`: region-weighted feature distillation loss corresponding to REM.
- `mmdet_kd/models/losses/gan_loss.py`: adversarial semantic alignment loss used by SAM.
- `mmdet_kd/models/losses/head_distill_loss.py`: classification and regression head distillation used by PCM.
- `mmdet_kd/models/discriminators/fpn_discriminator.py`: FPN-level discriminator for high-level semantic alignment.
- `mmdet_kd/hooks/dynamic_disc_hook.py`: discriminator/student update coordination.
- `mmdet_kd/hooks/lambda_schedule_hook.py`: distillation coefficient scheduling.
- `mmdet_kd/distillation/feature_align.py`: lightweight feature adaptation and alignment helpers.

## Entry Points

- `commands/train.py`: generic training wrapper around `mmengine.runner.Runner`.
- `commands/test.py`: generic evaluation wrapper around `mmengine.runner.Runner`.

## Config Integration

Configs under `configs/main/` use `custom_imports` to load `mmdet_kd` modules. Dataset roots can be set through `dataset_paths.json` or environment variables such as `COCO_ROOT`, `VOC_ROOT`, and `VISDRONE_ROOT`.

# RADNet

Official code package for **Region-Aware Adversarial Distillation (RAD)** for deployment-efficient lightweight object detection.

RAD is implemented as an MMDetection 3.x extension. The repository contains the training code, model wrappers, distillation losses, experiment configurations, documentation, and evaluation entry points needed to reproduce the paper settings. Teacher and student initialization weights are provided separately through Baidu Netdisk.

## Framework Overview

![RAD framework](docs/assets/rad_framework.png)

RAD uses a fixed high-capacity teacher to guide a lightweight student during training. The framework combines region-weighted feature transfer, adversarial semantic alignment, and detection-head prediction consistency, while keeping the student detector unchanged during inference.

## Repository Structure

```text
RADNet/
  commands/                 Generic MMEngine/MMDetection train and test entry points
  configs/
    _base_/                 Base datasets, models, schedules, and runtime configs
    main/                   Paper experiment configs for COCO, VOC, VisDrone, cross-backbone, and distillation baselines
    smoke/                  Small smoke-test configs
    supplementary/          Supplementary ablation configs
  mmdet_kd/                 RAD implementation and MMDetection extensions
    models/detectors/       Teacher-student detector wrappers, including RAD variants
    models/losses/          REM/SAM/PCM-related distillation losses
    models/discriminators/  SAM discriminator modules
    hooks/                  Training hooks for schedules and discriminator updates
    distillation/           Feature adaptation and distillation utilities
  checkpoints/
    student/                Place downloaded student initialization weights here
    teacher/                Place downloaded teacher/pretrained weights here
  docs/                     Environment, modification notes, and experiment command guide
    assets/                  README figures
  dataset_paths.py          Dataset path helper with environment-variable overrides
  dataset_paths.json        Editable dataset path template
  requirements.txt
  setup.py
```

## Checkpoints

Teacher and student initialization weights are not committed to this repository. Download them from Baidu Netdisk and place them under the corresponding `checkpoints/` subdirectories.

- Baidu Netdisk: https://pan.baidu.com/s/1Zmtz7X9t05_EA9glA6i5vQ?pwd=64yn
- Extraction code: `64yn`

Expected checkpoint layout after downloading:

```text
checkpoints/
  student/
    mobilenet-v3.pth
    mobilenet_v3_small.pth
    resnet18_imagenet.pth
    shufflenet_v2.pth
  teacher/
    resnet50_imagenet.pth
    retinanet_r50_fpn_2x_coco.pth
    yolov8x.pt
```

## What Is Not Included

The repository intentionally excludes:

- trained RAD student checkpoints produced by our experiments;
- teacher and student initialization weights, which are distributed through the Baidu Netdisk link above;
- `work_dirs`, logs, tensorboard files, metrics, and result JSON/CSV files;
- one-click reproduction launchers and local utility runners;
- private local dataset paths.

## Installation

The code was prepared for Python 3.8, PyTorch 2.0.1, CUDA 11.7, MMEngine 0.8.4, MMCV 2.0.1, and MMDetection 3.1.0. See `docs/ENVIRONMENT.md` for details.

```bash
conda create -n radnet python=3.8 -y
conda activate radnet
pip install -r requirements.txt
pip install -e .
```

Install a PyTorch/MMCV build compatible with your CUDA driver if your platform differs from the environment above.

## Data Preparation

Download datasets from their official sources:

- MS COCO 2017: https://cocodataset.org/#download
- PASCAL VOC 2007/2012: http://host.robots.ox.ac.uk/pascal/VOC/
- VisDrone 2019 DET: https://github.com/VisDrone/VisDrone-Dataset

Edit `dataset_paths.json`, or set environment variables before training:

```bash
export COCO_ROOT=/path/to/COCO
export VOC_ROOT=/path/to/VOCdevkit
export VISDRONE_ROOT=/path/to/VisDrone2019
export VISDRONE_TRAIN_ANN=/path/to/VisDrone2019-DET-train/annotations/train.json
export VISDRONE_VAL_ANN=/path/to/VisDrone2019-DET-val/annotations/val.json
```

Expected COCO layout:

```text
COCO/
  train2017/
  val2017/
  annotations/
    instances_train2017.json
    instances_val2017.json
```

Expected VOC layout:

```text
VOCdevkit/
  VOC2007/
  VOC2012/
```

## Training

Use `commands/train.py` with a config file. Example commands:

```bash
python commands/train.py configs/main/coco/retinanet_r18_fpn_1x_coco.py --work-dir work_dirs/main/coco/r18_baseline --seed 0
python commands/train.py configs/main/coco/rad_r50_to_r18_12e_corrected.py --work-dir work_dirs/main/coco/rad_r50_to_r18_12e --seed 0
python commands/train.py configs/main/voc/rad_r50_to_r18_12e.py --work-dir work_dirs/main/voc/rad_r50_to_r18_12e --seed 0
python commands/train.py configs/main/visdrone/rad_r50_to_r18_12e.py --work-dir work_dirs/main/visdrone/rad_r50_to_r18_12e --seed 0
python commands/train.py configs/main/cross_backbone/rad_mnetv3l.py --work-dir work_dirs/main/cross_backbone/rad_mnetv3l --seed 0
python commands/train.py configs/main/cross_backbone/rad_shufflev2.py --work-dir work_dirs/main/cross_backbone/rad_shufflev2 --seed 0
python commands/train.py configs/main/cross_backbone/rad_mnetv3s.py --work-dir work_dirs/main/cross_backbone/rad_mnetv3s --seed 0
```

## Evaluation

Use `commands/test.py` with the matching config and checkpoint:

```bash
python commands/test.py configs/main/coco/rad_r50_to_r18_12e_corrected.py path/to/checkpoint.pth --work-dir work_dirs/eval/coco_rad
```

## Paper Experiment Mapping

See `docs/REPRODUCE_TABLES.md` for the config files and command templates corresponding to each paper table.

## MMDetection Extension Points

See `docs/MMDETECTION_CHANGES.md` for a concise description of the code added on top of MMDetection.

## License

This project is released under the MIT License. Third-party dependencies and datasets follow their original licenses.

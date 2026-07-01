# Paper Experiment Command Guide

This file maps paper experiments to public config files and command templates. Trained RAD checkpoints and logs are not included in this repository.

## Standard COCO Teacher-Student Setting

Baseline student:

```bash
python commands/train.py configs/main/coco/retinanet_r18_fpn_1x_coco.py --work-dir work_dirs/main/coco/r18_baseline --seed 0
```

RAD R50 -> R18:

```bash
python commands/train.py configs/main/coco/rad_r50_to_r18_12e_corrected.py --work-dir work_dirs/main/coco/rad_r50_to_r18_12e --seed 0
```

Teacher config:

```bash
python commands/train.py configs/main/coco/retinanet_r50_fpn_2x_coco.py --work-dir work_dirs/main/coco/r50_teacher --seed 0
```

## VOC Generalization

```bash
python commands/train.py configs/main/voc/retinanet_r18_baseline_12e.py --work-dir work_dirs/main/voc/r18_baseline --seed 0
python commands/train.py configs/main/voc/rad_r50_to_r18_12e.py --work-dir work_dirs/main/voc/rad_r50_to_r18_12e --seed 0
```

## VisDrone Generalization

```bash
python commands/train.py configs/main/visdrone/retinanet_r18_baseline_12e.py --work-dir work_dirs/main/visdrone/r18_baseline --seed 0
python commands/train.py configs/main/visdrone/rad_r50_to_r18_12e.py --work-dir work_dirs/main/visdrone/rad_r50_to_r18_12e --seed 0
```

## Cross-Backbone Experiments

```bash
python commands/train.py configs/main/cross_backbone/retinanet_mnetv3l_baseline.py --work-dir work_dirs/main/cross_backbone/mnetv3l_baseline --seed 0
python commands/train.py configs/main/cross_backbone/rad_mnetv3l.py --work-dir work_dirs/main/cross_backbone/rad_mnetv3l --seed 0
python commands/train.py configs/main/cross_backbone/retinanet_shufflev2_baseline.py --work-dir work_dirs/main/cross_backbone/shufflev2_baseline --seed 0
python commands/train.py configs/main/cross_backbone/rad_shufflev2.py --work-dir work_dirs/main/cross_backbone/rad_shufflev2 --seed 0
python commands/train.py configs/main/cross_backbone/retinanet_mnetv3s_baseline.py --work-dir work_dirs/main/cross_backbone/mnetv3s_baseline --seed 0
python commands/train.py configs/main/cross_backbone/rad_mnetv3s.py --work-dir work_dirs/main/cross_backbone/rad_mnetv3s --seed 0
```

## Distillation Method Comparisons

```bash
python commands/train.py configs/main/distillation/crosskd_r50_to_r18_12e.py --work-dir work_dirs/main/distillation/crosskd_r50_to_r18_12e --seed 0
python commands/train.py configs/main/distillation/fgd_r50_to_r18_12e.py --work-dir work_dirs/main/distillation/fgd_r50_to_r18_12e --seed 0
python commands/train.py configs/main/distillation/pkd_r50_to_r18_12e.py --work-dir work_dirs/main/distillation/pkd_r50_to_r18_12e --seed 0
```

## Ablations

Supplementary ablation configs are stored under `configs/supplementary/generated/`. Run any config with the generic command:

```bash
python commands/train.py configs/supplementary/generated/B2-8_Full_RAD.py --work-dir work_dirs/supplementary/B2-8_Full_RAD --seed 0
```

## Evaluation Template

```bash
python commands/test.py CONFIG.py CHECKPOINT.pth --work-dir work_dirs/eval/EXPERIMENT_NAME
```

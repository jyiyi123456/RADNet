"""RetinaNet-R50-FPN teacher on VisDrone2019-DET (24e)."""

_base_ = "./retinanet_r50_teacher_12e.py"

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=24, val_interval=1)

param_scheduler = [
    dict(
        type="LinearLR",
        begin=0,
        end=500,
        start_factor=0.1,
        by_epoch=False,
    ),
    dict(
        type="MultiStepLR",
        begin=0,
        end=24,
        by_epoch=True,
        milestones=[16, 22],
        gamma=0.1,
    ),
]

work_dir = "work_dirs/main/visdrone/teacher_24e/seed0"

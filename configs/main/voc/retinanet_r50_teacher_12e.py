"""RetinaNet-R50-FPN teacher on VOC0712 (12e)."""

_base_ = ["./retinanet_r50_teacher_24e.py"]

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)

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
        end=12,
        by_epoch=True,
        milestones=[8, 11],
        gamma=0.1,
    ),
]

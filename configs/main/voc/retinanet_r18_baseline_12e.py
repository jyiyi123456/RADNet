"""RetinaNet-R18-FPN student baseline on VOC0712 (12e, no KD)."""

_base_ = ["./retinanet_r18_baseline_24e.py"]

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

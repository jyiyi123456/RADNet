"""One-epoch smoke test for VisDrone RAD using the 24e teacher checkpoint."""

import os

_base_ = "../../main/visdrone/rad_student_lr_0_0025_teacher24_r50_to_r18_12e.py"

teacher_checkpoint = os.environ.get(
    "VISDRONE_TEACHER_CHECKPOINT",
    "work_dirs/main/visdrone/smoke/teacher_24e/seed0/epoch_1.pth",
).replace("\\", "/")

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=99)
train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=8),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(indices=4),
)
test_dataloader = val_dataloader

model = dict(kd_cfg=dict(teacher_checkpoint=teacher_checkpoint))

default_hooks = dict(
    logger=dict(type="LoggerHook", interval=1),
    checkpoint=dict(
        _delete_=True,
        type="CheckpointHook",
        interval=1,
        max_keep_ckpts=1,
        save_best=None,
    ),
)

work_dir = "work_dirs/main/visdrone/smoke/rad_student_lr_0_0025_teacher24_12e/seed0"

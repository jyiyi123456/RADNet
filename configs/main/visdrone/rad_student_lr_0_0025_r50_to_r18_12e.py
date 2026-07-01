"""VisDrone RAD ablation: use the same student learning rate as the R18 baseline."""

_base_ = "./rad_r50_to_r18_12e.py"

optim_wrapper = dict(
    student=dict(
        optimizer=dict(lr=0.0025),
    ),
)

work_dir = "work_dirs/main/visdrone/rad_student_lr_0_0025_12e/seed0"

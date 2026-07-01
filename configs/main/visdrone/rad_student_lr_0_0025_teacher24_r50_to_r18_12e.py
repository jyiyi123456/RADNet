"""VisDrone RAD with baseline student LR and the best 24e teacher checkpoint."""

import json
import os

_base_ = "./rad_student_lr_0_0025_r50_to_r18_12e.py"

_search_root = os.path.abspath(os.getcwd())
while True:
    _candidate = os.path.join(_search_root, "dataset_paths.json")
    if os.path.isfile(_candidate):
        _stream = open(_candidate, "r", encoding="utf-8")
        try:
            _dataset_paths = json.load(_stream)
        finally:
            _stream.close()
        del _stream
        break
    _parent = os.path.dirname(_search_root)
    if _parent == _search_root:
        raise FileNotFoundError("Cannot locate dataset_paths.json from the current working directory.")
    _search_root = _parent

train_ann_file = os.environ.get(
    "VISDRONE_TRAIN_ANN",
    _dataset_paths["visdrone_train_ann"],
).replace("\\", "/")

train_dataloader = dict(
    dataset=dict(
        ann_file=train_ann_file,
    ),
)

_teacher_checkpoint_env = os.environ.get("VISDRONE_TEACHER_CHECKPOINT")
if _teacher_checkpoint_env:
    teacher_checkpoint = _teacher_checkpoint_env.replace("\\", "/")
else:
    _teacher_dir = os.path.join(
        os.getcwd(), "work_dirs", "main", "visdrone", "teacher_24e", "seed0"
    )
    _best_teacher_ckpts = []
    if os.path.isdir(_teacher_dir):
        for _name in os.listdir(_teacher_dir):
            if _name.startswith("best_coco_bbox_mAP_epoch_") and _name.endswith(".pth"):
                _path = os.path.join(_teacher_dir, _name)
                _best_teacher_ckpts.append((os.path.getmtime(_path), _path))
    if _best_teacher_ckpts:
        teacher_checkpoint = sorted(_best_teacher_ckpts, reverse=True)[0][1].replace("\\", "/")
    else:
        teacher_checkpoint = os.path.join(_teacher_dir, "epoch_24.pth").replace("\\", "/")
    del _best_teacher_ckpts

model = dict(kd_cfg=dict(teacher_checkpoint=teacher_checkpoint))

work_dir = "work_dirs/main/visdrone/rad_student_lr_0_0025_teacher24_12e/seed0"

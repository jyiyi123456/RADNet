"""Common VisDrone2019-DET settings for baseline, teacher, and RAD."""

from __future__ import annotations

import os
import json


def _load_dataset_paths() -> dict:
    search_root = os.path.abspath(os.getcwd())
    while True:
        candidate = os.path.join(search_root, "dataset_paths.json")
        if os.path.isfile(candidate):
            stream = open(candidate, "r", encoding="utf-8")
            try:
                return json.load(stream)
            finally:
                stream.close()
        parent = os.path.dirname(search_root)
        if parent == search_root:
            break
        search_root = parent
    raise FileNotFoundError("Cannot locate dataset_paths.json from the current working directory.")


_dataset_paths = _load_dataset_paths()

dataset_type = "CocoDataset"

data_root = os.environ.get("VISDRONE_ROOT", _dataset_paths["visdrone_root"]).replace("\\", "/").rstrip("/") + "/"
train_ann_file = os.environ.get(
    "VISDRONE_TRAIN_ANN",
    _dataset_paths.get("visdrone_train_ann", data_root + "VisDrone2019-DET-train/annotations/train.json"),
).replace("\\", "/")
val_ann_file = os.environ.get(
    "VISDRONE_VAL_ANN",
    _dataset_paths.get("visdrone_val_ann", data_root + "VisDrone2019-DET-val/annotations/val.json"),
).replace("\\", "/")

visdrone_classes = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)
metainfo = dict(classes=visdrone_classes)
backend_args = None

train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackDetInputs"),
]

test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=train_ann_file,
        data_prefix=dict(img="VisDrone2019-DET-train/images/"),
        metainfo=metainfo,
        filter_cfg=dict(filter_empty_gt=True, min_size=16),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img="VisDrone2019-DET-val/images/"),
        metainfo=metainfo,
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=val_ann_file,
    backend_args=backend_args,
    metric="bbox",
    classwise=True,
)
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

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

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
    param_scheduler=dict(type="ParamSchedulerHook"),
    checkpoint=dict(
        type="CheckpointHook",
        interval=1,
        max_keep_ckpts=3,
        save_best="coco/bbox_mAP",
        rule="greater",
    ),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="DetVisualizationHook"),
)

auto_scale_lr = dict(enable=False, base_batch_size=16)

import json
import os
from pathlib import Path


def get_configured_dataset_root(name, trailing_slash=True):
    paths = {
        "coco_full_root": "data/COCO",
        "coco_subset_root": "data/COCO_subset_20k",
        "coco_smoke_root": "data/COCO_mini",
        "voc_root": "data/VOCdevkit",
    }
    config_path = None
    search_roots = []
    env_project_root = os.environ.get("RADNET_PROJECT_ROOT")
    if env_project_root:
        search_roots.append(Path(env_project_root).expanduser())
    search_roots.append(Path.cwd())
    for root in list(search_roots):
        search_roots.extend(root.resolve().parents)
    for parent in search_roots:
        candidate = parent / "dataset_paths.json"
        if candidate.is_file():
            config_path = candidate
            break
    if config_path is not None:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        paths.update({key: value for key, value in loaded.items() if value is not None})
    env_name = {
        "coco_full_root": "COCO_ROOT",
        "coco_subset_root": "COCO_SUBSET_ROOT",
        "coco_smoke_root": "COCO_MINI_ROOT",
        "voc_root": "VOC_ROOT",
    }.get(name)
    if env_name and os.environ.get(env_name):
        paths[name] = os.environ[env_name]
    root = Path(paths[name]).expanduser().as_posix()
    if trailing_slash and not root.endswith("/"):
        root += "/"
    return root

dataset_type = "CocoDataset"
data_root = get_configured_dataset_root("coco_subset_root")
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
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="annotations/instances_train2017.json",
        data_prefix=dict(img="train2017/"),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=6,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="annotations/instances_val2017.json",
        data_prefix=dict(img="val2017/"),
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=data_root + "annotations/instances_val2017.json",
    metric="bbox",
    backend_args=backend_args,
)
test_evaluator = val_evaluator


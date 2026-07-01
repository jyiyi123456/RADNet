"""Auto-generated B-series experiment: B3-10-a level_scale_gamma=0.4."""

_base_ = ['../../main/coco/rad_r50_to_r18_12e.py']

dataset_type = "CocoDataset"
data_root = 'data/COCO_subset_20k/'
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


work_dir = "work_dirs/b_series/B3/B3-10-a_level_scale_gamma=0.4/seed0"

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)

experiment_meta = {'exp_id': 'B3-10-a', 'group': 'B3', 'title': 'level_scale_gamma=0.4', 'purpose': 'Hyperparameter sensitivity for model.distill_loss.level_scale_gamma.', 'changed_params': {'model.distill_loss.level_scale_gamma': 0.4}, 'dataset': 'coco_subset'}


model = dict(
    discriminator=dict(selected_levels=[2, 3, 4]),
    gan_loss=dict(level_weights=[1.0, 1.0, 1.0]),
    distill_loss=dict(level_scale_gamma=0.4),
    kd_cfg=dict(gan_levels=[2, 3, 4], separate_head_distill_scaling=True),
)



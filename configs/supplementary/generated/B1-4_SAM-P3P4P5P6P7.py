"""Auto-generated B-series experiment: B1-4 SAM-P3P4P5P6P7."""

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


work_dir = "work_dirs/b_series/B1/B1-4_SAM-P3P4P5P6P7/seed0"

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)

experiment_meta = {'exp_id': 'B1-4', 'group': 'B1', 'title': 'SAM-P3P4P5P6P7', 'purpose': 'Validate whether all-FPN adversarial KD is better than high-level-only SAM.', 'changed_params': {'model.discriminator.selected_levels': [0, 1, 2, 3, 4], 'model.kd_cfg.gan_levels': [0, 1, 2, 3, 4], 'model.gan_loss.level_weights': [1.0, 1.0, 1.0, 1.0, 1.0]}, 'dataset': 'coco_subset'}


model = dict(
    discriminator=dict(selected_levels=[0, 1, 2, 3, 4]),
    gan_loss=dict(level_weights=[1.0, 1.0, 1.0, 1.0, 1.0]),
    kd_cfg=dict(
        gan_levels=[0, 1, 2, 3, 4],
        separate_head_distill_scaling=True,
    )
)



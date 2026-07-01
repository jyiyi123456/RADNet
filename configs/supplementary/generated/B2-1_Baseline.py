"""Auto-generated B-series experiment: B2-1 Baseline."""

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


work_dir = "work_dirs/b_series/B2/B2-1_Baseline/seed0"

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)

experiment_meta = {'exp_id': 'B2-1', 'group': 'B2', 'title': 'Baseline', 'purpose': 'Student-only baseline on the COCO subset while preserving the same stage-training framework.', 'changed_params': {'REM': False, 'PCM': False, 'SAM': False, 'stage_lambda_weights': 0.0, 'stage_distill_weights': 0.0, 'stage_head_weights': 0.0}, 'dataset': 'coco_subset'}



optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=5e-3, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)

model = dict(
    kd_cfg=dict(
        lambda_gan=0.0,
        lambda_distill=0.0,
        head_distill_weight=0.0,
        d_steps=0,
        g_steps=0,
        separate_head_distill_scaling=True,
    ),
)

custom_hooks = [{'type': 'GANKDEpochSyncHook'},
 {'type': 'GANKDDynamicDiscriminatorHook',
  'adjust_interval': 600,
  'ema_alpha': 0.15,
  'score_high': 0.12,
  'score_low': -0.05,
  'loss_high': 0.55,
  'loss_low': 0.25,
  'lr_step_up': 1.05,
  'lr_step_down': 0.92,
  'lr_min': 1e-06,
  'lr_max': 8e-05,
  'lambda_step_up': 1.0,
  'lambda_step_down': 0.95,
  'lambda_min': 0.05,
  'lambda_max': 0.18,
  'status_interval': 2400},
 {'type': 'FixedEpochCheckpointHook',
  'epochs': [4],
  'filename_tmpl': 'epoch_{epoch}_stage1.pth',
  'save_optimizer': False,
  'save_param_scheduler': False},
 {'type': 'GANKDLambdaScheduleHook',
  'stage1_epochs': 4,
  'stage2_epochs': 10,
  'stage3_warmup_epochs': 2,
  'lambda_stage1': 0.0,
  'lambda_stage2': 0.0,
  'lambda_stage3_warmup': 0.0,
  'lambda_stage3': 0.0,
  'lambda_stage3_high': 0.0,
  'score_promote_threshold': 0.05,
  'score_drop_threshold': 0.05,
  'promote_patience': 120,
  'drop_patience': 30,
  'lambda_drop': 0.0,
  'log_interval': 100,
  'distill_stage1': 0.0,
  'distill_stage2': 0.0,
  'distill_stage3_warmup': 0.0,
  'distill_stage3': 0.0,
  'distill_stage3_high': 0.0,
  'distill_drop': 0.0,
  'head_stage1': 0.0,
  'head_stage2': 0.0,
  'head_stage3_warmup': 0.0,
  'head_stage3': 0.0,
  'head_stage3_high': 0.0,
  'head_drop': 0.0},
 {'type': 'EMAHook', 'begin_epoch': 1, 'momentum': 0.0005, 'update_buffers': True}]




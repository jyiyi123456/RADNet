import platform

default_scope = "mmdet"
custom_imports = dict(
    imports=["mmdet_kd.setup_mmpretrain", "mmpretrain.models"],
    allow_failed_imports=False,
)

mp_start = "spawn" if platform.system().lower().startswith("win") else "fork"
env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method=mp_start, opencv_num_threads=0))

vis_backends = [
    dict(type="LocalVisBackend"),
    dict(type="TensorboardVisBackend"),
]
visualizer = dict(type="DetLocalVisualizer", vis_backends=vis_backends, name="visualizer")

log_processor = dict(type="LogProcessor", window_size=50, by_epoch=True)

log_level = "INFO"
load_from = None
resume = False

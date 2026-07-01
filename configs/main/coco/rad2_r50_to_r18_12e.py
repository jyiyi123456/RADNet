"""RAD_2: paired discriminator/student updates for every COCO batch."""

_base_ = "./rad_r50_to_r18_12e.py"

# All model, data, optimizer, scheduler, hook, and evaluation settings are
# inherited unchanged from the original 12-epoch RAD experiment.  Only the
# detector training loop is replaced.
model = dict(
    type="RAD2Detector",
    kd_cfg=dict(
        d_steps=1,
        g_steps=1,
    ),
)

work_dir = "work_dirs/main/RAD_2/full/seed0"

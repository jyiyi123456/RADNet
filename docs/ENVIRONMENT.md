# Environment

The experiments were developed and checked under the following environment:

- Operating system: Windows 11
- GPU: NVIDIA RTX 4070 Ti SUPER
- Python: 3.8
- PyTorch: 2.0.1
- TorchVision: 0.15.2
- TorchAudio: 2.0.2
- CUDA: use the CUDA build compatible with PyTorch 2.0.1
- MMEngine: 0.8.4
- MMCV: 2.0.1
- MMDetection: 3.1.0
- MMPreTrain: 1.0.0
- timm: >= 0.9
- pycocotools: >= 2.0.7
- ultralytics: >= 8.2

Install with:

```bash
pip install -r requirements.txt
pip install -e .
```

For native Windows training, `commands/train.py` patches MMEngine runtime settings to use a Windows-compatible multiprocessing and distributed backend configuration.

Randomness:

- Use `--seed 0` for the paper-style default run.
- Configs use MMEngine randomness settings where applicable.
- Exact results may vary slightly across CUDA, cuDNN, GPU, and dependency versions.

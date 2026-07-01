from __future__ import annotations

from pathlib import Path

from setuptools import find_packages, setup


def read_requirements() -> list[str]:
    req_file = Path(__file__).with_name("requirements.txt")
    if req_file.exists():
        return [line.strip() for line in req_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return []


setup(
    name="radnet",
    version="1.0.0",
    description="Region-Aware Adversarial Distillation for lightweight object detection.",
    packages=find_packages(include=["mmdet_kd", "mmdet_kd.*"]),
    install_requires=read_requirements(),
    python_requires=">=3.8",
    include_package_data=True,
)


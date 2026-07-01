"""知识蒸馏检测器基础实现。"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from mmengine import ConfigDict
from mmengine.model import BaseModule
from mmengine.optim import OptimWrapper, OptimWrapperDict
from mmengine.runner.checkpoint import load_checkpoint

from mmdet.models.detectors import BaseDetector
from mmdet.registry import MODELS
from mmdet.structures.det_data_sample import DetDataSample


class BaseKDDetector(BaseDetector):
    """封装师生检测器的基础类，默认只更新学生模型并冻结教师模型。"""

    def __init__(
        self,
        student: ConfigDict,
        teacher: ConfigDict,
        data_preprocessor: Optional[BaseModule] = None,
        init_cfg: Optional[ConfigDict] = None,
        kd_cfg: Optional[Dict] = None,
    ) -> None:
        self.kd_cfg = kd_cfg or {}

        student_cfg = deepcopy(student)
        teacher_cfg = deepcopy(teacher)

        dp_cfg = data_preprocessor
        if dp_cfg is None and isinstance(student_cfg, dict):
            dp_cfg = deepcopy(student_cfg.get("data_preprocessor", None))

        super().__init__(data_preprocessor=dp_cfg, init_cfg=init_cfg)

        self.student = MODELS.build(student_cfg)
        self.teacher = MODELS.build(teacher_cfg)

        # 统一数据预处理器，避免师生预处理差异
        if self.student.data_preprocessor is not None and self.data_preprocessor is None:
            self.data_preprocessor = self.student.data_preprocessor
        if self.teacher.data_preprocessor is None and self.data_preprocessor is not None:
            # 拷贝一份，防止出现梯度共享问题
            self.teacher.data_preprocessor = deepcopy(self.data_preprocessor)

        self._freeze_teacher()
        teacher_ckpt = self.kd_cfg.get("teacher_checkpoint")
        if teacher_ckpt:
            self.load_teacher_checkpoint(teacher_ckpt)

    def _freeze_teacher(self) -> None:
        """冻结教师模型参数并切换到评估模式。"""
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

    def init_weights(self) -> None:
        """Initialise both student and teacher weights."""
        self.student.init_weights()
        if not self.kd_cfg.get("teacher_checkpoint"):
            self.teacher.init_weights()

    def load_teacher_checkpoint(self, checkpoint: str, map_location: str = "cpu") -> None:
        """加载教师模型权重。"""
        load_checkpoint(self.teacher, checkpoint, map_location=map_location, strict=True)

    def extract_student_feats(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """学生模型前向提取FPN特征。"""
        return self.student.extract_feat(inputs)

    def extract_teacher_feats(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """教师模型前向提取FPN特征。"""
        with torch.no_grad():
            return self.teacher.extract_feat(inputs)

    def extract_feat(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """兼容 BaseDetector 接口，返回学生特征。"""
        return self.extract_student_feats(inputs)

    def loss(
        self,
        inputs: torch.Tensor,
        data_samples: Sequence[DetDataSample],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """将检测损失计算委托给学生模型。"""
        return self.student.loss(inputs, data_samples, **kwargs)

    def predict(
        self,
        inputs: torch.Tensor,
        data_samples: Sequence[DetDataSample],
        rescale: bool = True,
    ) -> List[DetDataSample]:
        """学生模型负责推理预测。"""
        return self.student.predict(inputs, data_samples, rescale=rescale)

    def _standard_train_step(
        self,
        data: Dict,
        optim_wrapper: OptimWrapper | OptimWrapperDict,
    ) -> Dict:
        """仅训练学生模型的标准流程。"""
        if isinstance(optim_wrapper, OptimWrapperDict):
            optim_wrapper = optim_wrapper.get("student", None)
        if optim_wrapper is None or not isinstance(optim_wrapper, OptimWrapper):
            raise TypeError("A single student OptimWrapper is required for standard training.")

        data = self.data_preprocessor(data, training=True)
        inputs = data["inputs"]
        data_samples = data["data_samples"]

        losses = self.loss(inputs, data_samples)
        loss, log_vars = self.parse_losses(losses)
        optim_wrapper.update_params(loss)

        device = loss.device
        log_vars = {
            name: value
            if hasattr(value, "numel") and value.numel() == 1
            else torch.tensor(float(value), device=device)
            for name, value in log_vars.items()
        }

        num_samples = loss.new_tensor(float(len(data_samples)))
        return dict(loss=loss, log_vars=log_vars, num_samples=num_samples)

    def train_step(
        self,
        data: Dict,
        optim_wrapper: OptimWrapper | OptimWrapperDict,
    ) -> Dict:
        """默认训练接口，子类可重写以实现自定义蒸馏策略。"""
        return self._standard_train_step(data, optim_wrapper)

    def _forward(self, *args, **kwargs):
        """回退到学生模型的 `_forward` 实现。"""
        return self.student._forward(*args, **kwargs)

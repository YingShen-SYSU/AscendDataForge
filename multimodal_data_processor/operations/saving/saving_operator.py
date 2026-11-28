from abc import abstractmethod
from typing import Any, Dict, Optional, Union
import ray
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class SavingOperation(Operation):
    """数据保存操作抽象类。

    保存操作有副作用（写磁盘），Pipeline 据此跳过 Checkpoint（不可重复执行）。
    """

    operation_type = OperationType.SAVING
    IS_IO_OPERATION = True

    PARAMS_SCHEMA = {
        "category": "saving",
        "description": "数据保存操作抽象基类，子类需实现具体保存逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据保存操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            原样返回输入的MultimodalDataset（保存操作不修改数据）
        """
        pass
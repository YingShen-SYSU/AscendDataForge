from abc import abstractmethod
from typing import Any, Dict, Optional, Union
import ray
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class LoadingOperation(Operation):
    """数据加载操作抽象类。

    当作为 Pipeline 第一个算子时：从外部加载数据；
    当位于 Pipeline 中间时：透传前置算子的输出。
    """

    operation_type = OperationType.LOADING
    IS_IO_OPERATION = True

    PARAMS_SCHEMA = {
        "category": "loading",
        "description": "数据加载操作抽象基类，子类需实现具体加载逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: Optional[MultimodalDataset] = None) -> MultimodalDataset:
        """
        执行数据加载操作

        Args:
            dataset: 输入数据集，对于加载操作通常为None

        Returns:
            加载后的MultimodalDataset实例
        """
        pass
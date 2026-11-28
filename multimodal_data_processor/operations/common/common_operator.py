from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class CommonOperation(Operation):
    """通用操作抽象类

    提供通用/工具类操作的基类，子类需实现具体的处理逻辑。
    """

    operation_type = OperationType.UTILITY

    PARAMS_SCHEMA = {
        "category": "common",
        "description": "通用操作抽象基类，子类需实现具体逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行通用操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            处理后的MultimodalDataset
        """
        pass
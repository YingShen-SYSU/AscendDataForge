from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class MappingOperation(Operation):
    """数据映射操作抽象类

    提供数据映射操作的基类，子类需实现具体的映射逻辑。
    """

    operation_type = OperationType.MAPPING

    PARAMS_SCHEMA = {
        "category": "mapping",
        "description": "数据映射操作抽象基类，子类需实现具体映射逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据映射操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            映射后的MultimodalDataset
        """
        pass
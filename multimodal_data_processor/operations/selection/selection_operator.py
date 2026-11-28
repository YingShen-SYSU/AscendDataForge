from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class SelectionOperation(Operation):
    """精准筛选操作抽象类

    提供数据选择操作的基类，子类需实现具体的选择逻辑。
    """

    operation_type = OperationType.SELECTION

    PARAMS_SCHEMA = {
        "category": "selection",
        "description": "数据选择操作抽象基类，子类需实现具体选择逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行精准筛选操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            筛选后的MultimodalDataset
        """
        pass
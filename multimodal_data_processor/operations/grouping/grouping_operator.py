from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class GroupingOperation(Operation):
    """数据分组操作抽象类

    提供数据分组操作的基类，子类需实现具体的分组逻辑。
    """

    operation_type = OperationType.GROUPING

    PARAMS_SCHEMA = {
        "category": "grouping",
        "description": "数据分组操作抽象基类，子类需实现具体分组逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据分组操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            分组后的MultimodalDataset
        """
        pass
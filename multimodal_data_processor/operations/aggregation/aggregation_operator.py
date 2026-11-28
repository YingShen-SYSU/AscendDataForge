from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class AggregationOperation(Operation):
    """数据聚合操作抽象类

    提供数据聚合操作的基类，子类需实现具体的聚合逻辑。
    """

    operation_type = OperationType.AGGREGATION

    PARAMS_SCHEMA = {
        "category": "aggregation",
        "description": "数据聚合操作抽象基类，子类需实现具体聚合逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据聚合操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            聚合后的MultimodalDataset
        """
        pass
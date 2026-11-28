from abc import abstractmethod
from typing import Any, Dict, Optional
import ray
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class DeduplicationOperation(Operation):
    """高效去重操作抽象类

    提供数据去重操作的基类，子类需实现具体的去重逻辑。
    """

    operation_type = OperationType.DEDUPLICATION

    PARAMS_SCHEMA = {
        "category": "deduplication",
        "description": "数据去重操作抽象基类，子类需实现具体去重逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行高效去重操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            去重后的MultimodalDataset
        """
        pass

    @abstractmethod
    def deduplicate(self, dataset):
        """
        具体的去重逻辑

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            去重后的MultimodalDataset
        """
        pass
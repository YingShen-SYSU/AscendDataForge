from abc import abstractmethod
from typing import Any, Dict, Optional
import ray
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class FilteringOperation(Operation):
    """智能过滤操作抽象类

    提供数据过滤操作的基类，子类需实现具体的过滤逻辑。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "数据过滤操作抽象基类，子类需实现具体过滤逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行智能过滤操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            过滤后的MultimodalDataset
        """
        pass

    @abstractmethod
    def filter(self, dataset):
        """
        具体的过滤逻辑

        Args:
            dataset: 输入数据集

        Returns:
            过滤后的数据集
        """
        pass

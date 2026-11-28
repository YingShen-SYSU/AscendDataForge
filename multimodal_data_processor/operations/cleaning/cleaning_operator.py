from abc import abstractmethod
from typing import Any, Dict, Optional, Union
import ray
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class CleaningOperation(Operation):
    """数据清洗操作抽象类

    提供数据清洗操作的基类，子类需实现具体的清洗逻辑。
    """

    operation_type = OperationType.CLEANING

    PARAMS_SCHEMA = {
        "category": "cleaning",
        "description": "数据清洗操作抽象基类，子类需实现具体清洗逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据清洗操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            清洗后的MultimodalDataset
        """
        pass
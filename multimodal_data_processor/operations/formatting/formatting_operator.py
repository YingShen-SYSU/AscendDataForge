from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class FormattingOperation(Operation):
    """标准化格式化操作抽象类

    提供数据格式化操作的基类，子类需实现具体的格式化逻辑。
    """

    operation_type = OperationType.FORMATTING

    PARAMS_SCHEMA = {
        "category": "formatting",
        "description": "数据格式化操作抽象基类，子类需实现具体格式化逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行标准化格式化操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            格式化后的MultimodalDataset
        """
        pass
from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class GenerationOperation(Operation):
    """数据生成操作抽象类

    提供数据生成操作的基类，子类需实现具体的数据生成逻辑。
    """

    operation_type = OperationType.GENERATION

    PARAMS_SCHEMA = {
        "category": "generation",
        "description": "数据生成操作抽象基类，子类需实现具体生成逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据生成操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            生成后的MultimodalDataset
        """
        pass
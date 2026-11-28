from abc import abstractmethod
from typing import Any, Dict, Optional
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class AugmentationOperation(Operation):
    """数据增强操作抽象类

    提供数据增强操作的基类，子类需实现具体的增强逻辑。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "数据增强操作抽象基类，子类需实现具体增强逻辑",
        "params": {},
        "example": {},
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)

    @abstractmethod
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行数据增强操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            增强后的MultimodalDataset
        """
        pass
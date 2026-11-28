"""融合操作符，将多个操作合并为一个原子操作以提高性能和一致性"""

import logging
from typing import List, Any, Dict, Optional

logger = logging.getLogger(__name__)
import ray
from ray.data import Dataset
from ...core.operation import Operation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class FusionOperation(Operation):
    """融合操作，将多个操作合并为一个原子操作

    这个操作允许将一系列操作合并为单个原子操作，从而:
    1. 减少中间数据传输开销
    2. 提高执行效率
    3. 保证操作的原子性
    """

    # 设置操作类型为UTILITY
    operation_type = OperationType.UTILITY


    PARAMS_SCHEMA = {
        "category":    "common",
        "description": "融合操作：将多个 Operation 实例合并为一个原子操作以减少中间传输开销。注意：需通过 Python API 传入 Operation 实例列表，不支持纯字符串配置",
        "params":      {},
        "example":     {},
    }

    def __init__(self, operations: List[Operation], params: Optional[Dict[str, Any]] = None):
        """
        初始化融合操作

        Args:
            operations: 要融合的操作列表
            params: 额外参数
        """
        super().__init__(params or {})
        if not operations:
            raise ValueError("至少需要一个操作进行融合")

        self.operations = operations
        self.name = f"FusionOperation({len(self.operations)} ops)"

        # 收集融合操作的信息
        self.operation_names = [op.name for op in operations]

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行融合操作

        Args:
            dataset: 输入MultimodalDataset

        Returns:
            处理后的MultimodalDataset
        """
        result = dataset

        # 依次执行所有融合的操作
        for i, operation in enumerate(self.operations):
            logger.info("Executing fused operation %s/%s: %s", i+1, len(self.operations), operation.name)
            result = operation.execute(result)

        return result

    def get_fused_operations(self) -> List[Operation]:
        """获取融合的操作列表"""
        return self.operations.copy()
        
    def get_operation_names(self) -> List[str]:
        """获取融合操作的名称列表"""
        return self.operation_names.copy()

    def __repr__(self) -> str:
        return f"{self.name} -> {[op.name for op in self.operations]}"
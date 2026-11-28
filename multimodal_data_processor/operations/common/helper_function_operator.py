from typing import Any, Dict, Optional
from .common_operator import CommonOperation
from ...core.dataset import MultimodalDataset


class HelperFunctionOperation(CommonOperation):
    """辅助函数操作"""


    PARAMS_SCHEMA = {
        "category":    "common",
        "description": "辅助函数操作",
        "params":      {},
        "example":     {},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        # TODO: 实现辅助函数逻辑
        raise NotImplementedError("HelperFunctionOperation.execute() not implemented")
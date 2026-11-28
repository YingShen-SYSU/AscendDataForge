from typing import Any, Dict, Optional
from .formatting_operator import FormattingOperation
from ...core.dataset import MultimodalDataset


class UniformFormatConversionOperation(FormattingOperation):
    """统一格式转换操作"""


    PARAMS_SCHEMA = {
        "category":    "formatting",
        "description": "统一格式转换",
        "params":      {},
        "example":     {},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        # TODO: 实现统一格式转换的逻辑
        raise NotImplementedError("UniformFormatConversionOperation.execute() not implemented")
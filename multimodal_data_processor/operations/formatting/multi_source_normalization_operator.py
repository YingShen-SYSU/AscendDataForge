from typing import Any, Dict, Optional
from .formatting_operator import FormattingOperation
from ...core.dataset import MultimodalDataset


class MultiSourceNormalizationOperation(FormattingOperation):
    """多源归一化操作"""


    PARAMS_SCHEMA = {
        "category":    "formatting",
        "description": "多源数据规范化",
        "params":      {},
        "example":     {},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        # TODO: 实现多源数据归一化的逻辑
        raise NotImplementedError("MultiSourceNormalizationOperation.execute() not implemented")
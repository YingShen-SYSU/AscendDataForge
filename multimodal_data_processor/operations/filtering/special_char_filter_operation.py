from typing import Iterable, List, Any, Dict, Optional
from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class SpecialCharFilterOperation(FilteringOperation):
    """基于特殊字符过滤文本

    过滤包含指定特殊字符的文本样本。如果文本中包含任何指定的特殊字符，则该样本将被过滤掉。
    常用于过滤包含HTML标签、路径分隔符等特殊字符的文本。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "过滤包含指定特殊字符的文本样本",
        "params": {
            "special_chars": {
                "type": "array",
                "required": False,
                "default": ["<", ">", "`", "/"],
                "description": "特殊字符列表"
            },
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待过滤文本的字段名"
            }
        },
        "example": {
            "special_chars": ["<", ">", "`"],
            "text_key": "text"
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        special_chars = self.params.get('special_chars', ["<", ">", "`", "/"])
        text_key = self.params.get('text_key', 'text')

        special_chars_list = list(special_chars)

        def special_char_filter(row):
            text = row.get(text_key, "")
            if text is None:
                return False
            text = str(text)

            for ch in special_chars_list:
                if ch and (ch in text):
                    return False
            return True

        return dataset.filter(special_char_filter)

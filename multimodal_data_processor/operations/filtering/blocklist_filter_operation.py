import re
from typing import Iterable, Callable, Optional, List, Any, Dict
from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


def _default_tokenize_en(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", (text or "").lower())


class BlocklistFilterOperation(FilteringOperation):
    """基于黑名单过滤样本

    根据黑名单词汇过滤文本样本。支持子字符串匹配和Token匹配两种模式。
    - match_mode='substring': 计算在文本中以子字符串形式出现的关键词
    - match_mode='token': 计算与关键词完全匹配的token数量
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "基于黑名单词汇过滤文本样本，支持子字符串匹配和Token匹配模式",
        "params": {
            "blocklist": {
                "type": "array",
                "required": True,
                "description": "黑名单词汇列表"
            },
            "max_hits": {
                "type": "integer",
                "required": False,
                "default": 0,
                "description": "最大允许的命中次数，超过则过滤"
            },
            "match_mode": {
                "type": "string",
                "required": False,
                "default": "substring",
                "description": "匹配模式：'substring' 子字符串匹配 或 'token' Token匹配"
            },
            "case_insensitive": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否忽略大小写"
            },
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待过滤文本的字段名"
            }
        },
        "example": {
            "blocklist": ["spam", "abuse"],
            "max_hits": 0,
            "match_mode": "substring",
            "text_key": "text"
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        blocklist = self.params.get('blocklist', [])
        max_hits = self.params.get('max_hits', 0)
        match_mode = self.params.get('match_mode', 'substring')
        case_insensitive = self.params.get('case_insensitive', True)
        text_key = self.params.get('text_key', 'text')

        # 预处理黑名单
        bl = list(blocklist) if blocklist is not None else []
        if case_insensitive:
            bl = [str(x).lower() for x in bl]
        else:
            bl = [str(x) for x in bl]
        blockset = set(bl)

        def blocklist_filter(row):
            text = row.get(text_key, "")
            if text is None:
                return False
            text = str(text)
            t = text.lower() if case_insensitive else text

            hits = 0
            if len(bl) == 0:
                return True

            if match_mode == "token":
                tokens = _default_tokenize_en(t)
                for tok in tokens:
                    if tok in blockset:
                        hits += 1
                        if hits > max_hits:
                            return False
                return True

            # substring (default)
            for kw in bl:
                if kw and (kw in t):
                    hits += 1
                    if hits > max_hits:
                        return False
            return True

        return dataset.filter(blocklist_filter)

import re
from typing import Any, Dict, Optional
from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


# 零宽字符：肉眼不可见，会打断 HTML 实体/标签/乱码串的子串匹配，需最先清除
_ZERO_WIDTH_RE = re.compile(r'[\u200b\u200c\u200d\u2060\ufeff]')

# 滥用的 emoji / 装饰符号（限定表情符号区段，不含正常标点如 … — “”）
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF"   # 补充符号与表情
    "\U00002600-\U000026FF"     # 杂项符号（含 ⚠ ⚡）
    "\U00002700-\U000027BF"     # 装饰符号（含 ✨ ❗ ❓）
    "\U00002B00-\U00002BFF"     # 杂项符号与箭头（含 ⭐）
    "\U0001F1E6-\U0001F1FF"     # 区域指示符
    "\U0000FE00-\U0000FE0F"     # 变体选择符
    "\U0000203C\U00002049\U000020E3]+",  # ‼ ⁉ 组合键帽
    flags=re.UNICODE,
)


class RemoveInvisibleCharsOperation(AugmentationOperation):
    """移除不可见字符与滥用 emoji

    清除两类会干扰后续文本清洗的字符：
    - 零宽字符（U+200B/200C/200D/2060/FEFF）：肉眼不可见，但会把 HTML 实体、
      标签、乱码串从中间切开，导致后续正则无法命中
    - 滥用 emoji / 装饰符号：内容农场式噪声，且常出现在标签或实体内部

    必须在 HTML 标签/实体清洗之前执行：emoji 可能出现在标签内部
    （如 "</💰💰💰li>"、"&l💰t;"），使标签/实体正则无法命中；
    若先剥离标签再删 emoji，会残留 "</li>"、"&lt;" 这类尾巴。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "移除零宽字符与滥用 emoji，避免其打断后续 HTML/乱码清洗",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待处理文本的字段名"
            },
            "remove_zero_width": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否移除零宽字符"
            },
            "remove_emoji": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否移除 emoji 与装饰符号"
            }
        },
        "example": {
            "text_key": "text",
            "remove_zero_width": True,
            "remove_emoji": True
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')
        remove_zero_width = self.params.get('remove_zero_width', True)
        remove_emoji = self.params.get('remove_emoji', True)

        def remove_invisible(row):
            text = row.get(text_key, "")
            text = "" if text is None else str(text)

            if remove_zero_width:
                text = _ZERO_WIDTH_RE.sub('', text)
            if remove_emoji:
                text = _EMOJI_RE.sub('', text)

            row[text_key] = text
            return row

        return dataset.map(remove_invisible)

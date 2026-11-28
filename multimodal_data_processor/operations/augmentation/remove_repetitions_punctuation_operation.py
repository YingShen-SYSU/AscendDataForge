import re
from typing import Any, Dict, Optional
from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


_PUNC_RUN_RE = re.compile(r"([!！?？,，。\.、;；:：~～—─\-])\1{1,}")
_MULTI_DOTS_RE = re.compile(r"\.{2,}")
# 多个中文省略号折叠为一个
_ELLIPSIS_RE = re.compile(r"…{2,}")
# 关键词堆砌：同一 2-8 字中文词以标点分隔重复 3 次以上，折叠为一次
_STUFF_RE = re.compile(r"([\u4e00-\u9fa5]{2,8})(?:[？?、,，~～]\s*\1){2,}")
# 仅折叠非换行的空白（空格/制表符/\r 等），保留 \n 以维持段落与条款结构
_SPACE_RE = re.compile(r"[^\S\n]+")
# CJK 字符间的空白（停用词/模板删除后可能遗留）：中文正文无需空格，直接删除
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])")
# 行首孤立标点（前缀短语被删后标点落到行首）；不包括左括号/书名号等合法开头
_LINE_LEAD_PUNC_RE = re.compile(r"(?m)^[ \t]*[，,。．、；;：:！!？?·]+[ \t]*")
# 纯标点/空白行（模板整句被删后只剩标点）
_PUNC_ONLY_LINE_RE = re.compile(r"(?m)^[ \t]*[，,。．、；;：:！!？?·|\s]+[ \t]*$")
# 相邻终止符折叠：句末终止符后跟一或多组（空白/次要标点 + 终止符）-> 保留首个
# （模板短语被删后常遗留 "。 。" / "。。" 这类相邻空标点）
_ADJ_PUNC_RE = re.compile(r"([。！？;；])(?:[\s，,、．]*[。！？;；])+")
# 3 行以上连续空行折叠为 2 行
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[^\S\n]+\n")
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(\s+\1\b){1,}", flags=re.IGNORECASE)
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")


class RemoveRepetitionsPunctuationOperation(AugmentationOperation):
    """移除重复标点和重复词语

    清理文本中的重复标点符号（如多个连续的问号、逗号等）和重复词语。
    同时修复多余的空格。这有助于规范化文本格式，提高可读性。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "移除重复的标点符号和重复的词语",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待处理文本的字段名"
            },
            "keep_repeat_char": {
                "type": "integer",
                "required": False,
                "default": 2,
                "description": "保留重复字符的最大次数"
            }
        },
        "example": {
            "text_key": "text",
            "keep_repeat_char": 2
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')
        keep_repeat_char = self.params.get('keep_repeat_char', 2)

        def remove_repetitions(row):
            text = row.get(text_key, "")
            text = "" if text is None else str(text)

            text = _PUNC_RUN_RE.sub(r"\1", text)
            text = _MULTI_DOTS_RE.sub("...", text)
            text = _ELLIPSIS_RE.sub("…", text)

            # 折叠行内空白但保留换行，再清理行尾空格与过多空行
            text = _SPACE_RE.sub(" ", text)
            text = _TRAILING_WS_RE.sub("\n", text)
            text = _BLANK_LINES_RE.sub("\n\n", text)
            text = text.strip()

            text = _REPEAT_WORD_RE.sub(r"\1", text)
            # 折叠标点分隔的关键词堆砌（如 "赔偿？赔偿？赔偿" -> "赔偿"）
            text = _STUFF_RE.sub(r"\1", text)

            # 清理模板短语/前缀删除后遗留的孤立标点
            text = _CJK_SPACE_RE.sub("", text)          # 残留的 CJK 间空格
            text = _ADJ_PUNC_RE.sub(r"\1", text)        # 句末符后的多余标点
            text = _PUNC_ONLY_LINE_RE.sub("", text)     # 纯标点行
            text = _LINE_LEAD_PUNC_RE.sub("", text)     # 行首孤立标点
            text = _BLANK_LINES_RE.sub("\n\n", text)    # 清理后可能产生的多余空行
            text = text.strip()

            if keep_repeat_char >= 1:
                text = _REPEAT_CHAR_RE.sub(lambda m: m.group(1) * keep_repeat_char, text)

            row[text_key] = text
            return row

        return dataset.map(remove_repetitions)

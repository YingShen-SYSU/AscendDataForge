import re
from typing import Any, Dict, Optional
from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


# 句末终止符：其后的换行判定为合法段落换行
_TERMINATORS = set("。！？；：!?;:.）)】」』》…")

# 换行「之后」若是这些结构起始，也判定为合法换行（条款号 / 书名号标题 / 编号列表）
_KEEP_NEXT_RE = re.compile(
    r'^[ \t]*(?:'
    r'第[0-9一二三四五六七八九十百千]+[条章节款项]'   # 第三十五条
    r'|《'                                              # 书名号标题起始
    r'|[0-9０-９]{1,3}[、.．)）]'                        # 1、 2.
    r'|[（(][一二三四五六七八九十0-9]{1,3}[)）]'         # （一）(1)
    r'|[一二三四五六七八九十]{1,3}[、.．]'               # 一、
    r')'
)


class DeshredNewlinesOperation(AugmentationOperation):
    """去碎片化：删除注入的换行，保留合法段落换行

    低质量网页文本中，随机换行常出现在词语、HTML 实体、标签、关键词堆砌的
    内部，把它们「切碎」，导致下游正则全部失效。典型表现：

    - HTML 实体被换行切开后，实体正则无法匹配，只能残留 "lip;" 这类尾巴
    - 关键词堆砌被换行切开后，堆砌折叠规则失效
    - 乱码串被换行切开后，乱码还原映射无法命中

    本算子用「句末标点边界」区分真假换行：仅保留紧跟句末终止符（。！？；：等）
    或位于条款号/书名号标题/编号列表之前的换行，其余换行一律删除，使被切碎的
    实体/标签/堆砌重新连续，让下游算子恢复生效。

    应在零宽字符/emoji 清除之后、HTML 实体与标签剥离之前执行。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "删除注入的碎片化换行，仅保留句末或结构起始前的合法换行",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待处理文本的字段名"
            }
        },
        "example": {
            "text_key": "text"
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')

        def deshred(row):
            text = row.get(text_key, "")
            text = "" if text is None else str(text)

            text = text.replace("\r\n", "\n").replace("\r", "\n")
            if "\n" not in text:
                row[text_key] = text
                return row

            parts = re.split(r'(\n+)', text)
            out = []
            for k, seg in enumerate(parts):
                if k % 2 == 0:
                    out.append(seg)
                    continue
                prev = "".join(out).rstrip(" \t")
                prev_char = prev[-1:] if prev else ""
                nxt = parts[k + 1] if k + 1 < len(parts) else ""
                keep = (prev_char in _TERMINATORS) or bool(_KEEP_NEXT_RE.match(nxt))
                out.append("\n" if keep else "")

            row[text_key] = "".join(out)
            return row

        return dataset.map(deshred)

import re
from typing import Any, Dict, Optional
from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


# CJK 字符之间的空白（空格/制表符）：中文正文无需空格，噪声常在字/乱码间插空格，
# 折叠后可让被切碎的乱码串重新连续，供乱码还原命中
_CJK_SPACE_RE = re.compile(r'(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])')

# 内置乱码逆映射：UTF-8 中文被误按 GBK 解码后的典型结果（中文常用词示例表）。
# 键为乱码串、值为正确词。
DEFAULT_MOJIBAKE_MAP = {
    "浣跨敤": "用户", "娉曞緥": "法律", "鏈嶅姟": "服务",
    "闃呰": "阅读", "鍚堝悓": "合同", "瑙勫畾": "规定",
    "鏉冨埄": "权利", "涔夊姟": "义务", "娉曢櫌": "法院",
    "鍒ゅ喅": "判决", "璧斿伩": "赔偿", "璇佹嵁": "证据",
    "鍔冲姩": "劳动", "宸ヨ祫": "工资", "瑙ｉ櫎": "解除",
    "鍘熷憡": "原告", "琚憡": "被告", "绾犱唤": "纠纷",
    "鍗忚": "协议", "浠茶": "仲裁", "涓婅瘔": "上诉",
    "審垽": "审判", "鎵ц": "执行", "申璇": "申请",
}


class RestoreMojibakeOperation(AugmentationOperation):
    """还原乱码（mojibake）为正确文字

    修复 UTF-8 中文被误按 GBK/Latin-1 解码产生的乱码串，把形如 "娉曞緥" 的乱码
    还原为原本的中文词。采用「乱码串 -> 正确词」的确定性映射表做替换，
    精准且不会误伤正常文本。

    映射表通过 mojibake_map 参数传入（键为乱码串、值为正确词）。未传入时使用内置的
    DEFAULT_MOJIBAKE_MAP（中文常用词示例表）。替换按键长度降序进行，避免短键先命中
    而截断长键。

    本算子应放在格式清洗链的最后：零宽字符、HTML 实体、碎片化换行都会把乱码串从中间
    切开，只有先清除它们、乱码串重新连续后，替换命中率才最高。collapse_cjk_space
    默认开启，用于折叠 CJK 之间残留的空格，这是乱码还原能命中的前提之一。

    需要注意：本算子只能还原映射表中已知的乱码串，不是通用编码修复器。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "基于映射表还原乱码串为正确文字，并可折叠 CJK 间残留空格",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待处理文本的字段名"
            },
            "mojibake_map": {
                "type": "object",
                "required": False,
                "default": {},
                "description": "乱码逆映射表（乱码串 -> 正确词）；为空时使用内置默认表"
            },
            "collapse_cjk_space": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否折叠 CJK 字符之间的空格/制表符（乱码还原的前置步骤）"
            }
        },
        "example": {
            "text_key": "text",
            "mojibake_map": {},
            "collapse_cjk_space": True
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')
        collapse_cjk_space = self.params.get('collapse_cjk_space', True)

        mojibake_map = self.params.get('mojibake_map') or DEFAULT_MOJIBAKE_MAP
        # 按键长度降序替换，避免短乱码串先命中导致长串被截断
        garbled_keys = sorted((k for k in mojibake_map if k), key=len, reverse=True)

        def restore_mojibake(row):
            text = row.get(text_key, "")
            text = "" if text is None else str(text)

            if collapse_cjk_space:
                text = _CJK_SPACE_RE.sub('', text)
            for garbled in garbled_keys:
                if garbled in text:
                    text = text.replace(garbled, mojibake_map[garbled])

            row[text_key] = text
            return row

        return dataset.map(restore_mojibake)

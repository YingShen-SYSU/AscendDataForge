import re
from typing import Any, Dict, Optional
from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


# HTML 实体：&nbsp; &amp; &hellip; &#39; &#x27; 等（含缺失分号的残缺写法）
_HTML_ENTITY_RE = re.compile(r'&\w{1,8};?|&#\d{1,5};?|&#[xX][0-9a-fA-F]{1,4};?')

# 残留的实体碎片（& 与实体名被换行/零宽切开后重组失败时的尾巴）
_ENTITY_FRAG_RE = re.compile(r'&?(?:nbsp|hellip|mdash|ndash|quot|copy|reg|amp);')

# <script>/<style> 连同其内部脚本/样式内容一并删除
_SCRIPT_STYLE_RE = re.compile(r'<(script|style)\b[^>]*>.*?</\1>', flags=re.DOTALL | re.IGNORECASE)

# HTML 注释（含被切碎的变体）
_HTML_COMMENT_RE = re.compile(r'<!-{1,2}.*?-{1,2}>', flags=re.DOTALL)

# 常规 HTML 标签（仅匹配以字母开头的标签，避免误伤中文正文里的左尖括号）
_TAG_RE = re.compile(r'</?[a-zA-Z][^>]*>')

# 尖括号内含中文的片段。低质量网页文本中，HTML 标签碎片会与中文正文粘连，
# 形成 "<诉求要求div class=...>"、"</纠纷div>" 这类复合噪声。
# 但中文书面语存在【合法】的嵌套书名号引用，内层习惯写作尖括号形式，例如
#   《关于适用<某某文献名称>的说明》
# 这类内层标题为纯中文/中文标点/数字，不含 ASCII 字母。
# 故以「内部是否含 ASCII 字母」区分：纯中文 -> 合法引用保留；含 ASCII -> 噪声清洗。
_ANGLE_CJK_RE = re.compile(r'<[^<>]*[\u4e00-\u9fff][^<>]*>')

# 复合体内部的 ASCII 碎片：HTML 词元 + 可选属性（class="..." 等），以及残留标签标点
_INNER_ASCII_RE = re.compile(r'[A-Za-z][\w\-]*(?:\s*=\s*(?:"[^"]*"|\'[^\']*\'))?')
_INNER_TAGPUNC_RE = re.compile(r'[<>/="\\]')


def _strip_composite_tag(match):
    """处理尖括号内含中文的片段。

    内部无 ASCII 字母时视为合法的中文嵌套引用：保留尖括号与内容，仅清除内部混入的
    空白/换行（标题内部不含空白）。内部含 ASCII 字母时视为复合噪声：剔除尖括号
    与 ASCII 词元/属性，仅保留中文/中文标点/数字。
    """
    span = match.group(0)
    inner = span[1:-1]
    if not re.search(r'[A-Za-z]', inner):
        return '<' + re.sub(r'\s+', '', inner) + '>'
    inner = _INNER_ASCII_RE.sub('', inner)
    inner = _INNER_TAGPUNC_RE.sub('', inner)
    inner = re.sub(r'\s+', '', inner)
    return inner


class CleanHtmlNoiseOperation(AugmentationOperation):
    """清理 HTML 结构噪声，保留正文与合法尖括号引用

    按依赖顺序清除网页抓取残留的结构噪声：

    1. HTML 实体（&nbsp; &hellip; &#x27; 等）
    2. 实体碎片（被换行/零宽切开后重组失败的尾巴）
    3. script/style 标签及其内部脚本、样式内容
    4. HTML 注释
    5. 常规 HTML 标签（剥离标签本体，保留标签内正文）
    6. 尖括号内含中文的复合噪声片段

    针对中文文本做了专门保护：中文书面语存在合法的嵌套书名号引用，内层标题习惯写作
    "《关于适用<某某文献名称>的说明》" 这类尖括号形式。这类引用内部为纯中文，
    与含 ASCII 字母的标签碎片可以可靠区分，因此默认原样保留，不会被当作
    HTML 标签删除。

    建议在 RemoveInvisibleCharsOperation 与 DeshredNewlinesOperation 之后执行：
    零宽字符与碎片化换行会把实体和标签切碎，先清除它们才能让本算子的正则命中。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "清理 HTML 实体/注释/标签等结构噪声，可保护中文合法尖括号引用",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待处理文本的字段名"
            },
            "remove_entities": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否移除 HTML 实体及其碎片"
            },
            "remove_comments": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否移除 HTML 注释"
            },
            "protect_cjk_angle_refs": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否保护纯中文尖括号引用（中文书名号嵌套引用）"
            }
        },
        "example": {
            "text_key": "text",
            "remove_entities": True,
            "remove_comments": True,
            "protect_cjk_angle_refs": True
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')
        remove_entities = self.params.get('remove_entities', True)
        remove_comments = self.params.get('remove_comments', True)
        protect_refs = self.params.get('protect_cjk_angle_refs', True)

        def clean_html(row):
            text = row.get(text_key, "")
            text = "" if text is None else str(text)

            # 1) 实体需先于标签剥离，否则实体解码残留会被误当正文
            if remove_entities:
                text = _HTML_ENTITY_RE.sub('', text)
                text = _ENTITY_FRAG_RE.sub('', text)
            # 2) script/style 连内容删除，需早于通用标签剥离
            text = _SCRIPT_STYLE_RE.sub('', text)
            if remove_comments:
                text = _HTML_COMMENT_RE.sub('', text)
            # 3) 剥离其余标签，保留标签内正文
            text = _TAG_RE.sub('', text)
            # 4) 处理与中文粘连的复合尖括号片段
            if protect_refs:
                text = _ANGLE_CJK_RE.sub(_strip_composite_tag, text)

            row[text_key] = text
            return row

        return dataset.map(clean_html)

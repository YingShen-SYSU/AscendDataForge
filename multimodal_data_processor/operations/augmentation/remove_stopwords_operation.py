import re
from typing import Any, Dict, Optional, List

from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_nlp_backend, get_default_stopwords


class RemoveStopwordsOperation(AugmentationOperation):
    """移除停用词

    从文本中移除英语停用词（如 'the', 'is', 'at', 'which' 等）。
    支持自定义停用词列表，可以添加额外的停用词或保留某些停用词。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "从文本中移除英语停用词",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "输入文本的字段名"
            },
            "custom_stopwords": {
                "type": "array",
                "required": False,
                "default": [],
                "description": "自定义停用词列表"
            }
        },
        "example": {
            "text_key": "text",
            "custom_stopwords": []
        }
    }

    def _get_stopwords(self, custom_stopwords: List[str]):
        """按需加载停用词"""
        # 使用公共NLP后端获取停用词
        nlp = get_nlp_backend()
        stopwords = nlp.get_stopwords()

        if stopwords:
            base_stopwords = set(stopwords.words('english'))
        else:
            # 降级方案
            base_stopwords = get_default_stopwords()

        if custom_stopwords:
            base_stopwords.update(set(custom_stopwords))

        return base_stopwords

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')
        custom_stopwords = self.params.get('custom_stopwords', [])
        # 是否删除基础英文停用词（the/to/of/and...）。
        # 中文法律语料中，英文多为法条译文，删除英文虚词会破坏正文且无收益，
        # 故允许调用方关闭；默认 True 以兼容其他调用场景。
        remove_base = self.params.get('remove_base_stopwords', True)

        # 基础英文停用词（NLTK 或降级方案），均为纯字母单词
        if remove_base:
            nlp = get_nlp_backend()
            stopwords = nlp.get_stopwords()
            if stopwords:
                base_stopwords = set(stopwords.words('english'))
            else:
                base_stopwords = get_default_stopwords()
        else:
            base_stopwords = set()

        # 基础英文停用词一律用「整词」（词边界）匹配。
        # 若用子串匹配会误伤正文：如 "re" 删掉 "href" 中的 re -> "hf"、
        # "on" 删掉 "section" 中的 on、"as" 删掉 "class" 中的 as，破坏 HTML 与英文单词。
        base_words = sorted({w for w in base_stopwords if w}, key=len, reverse=True)
        base_pattern = None
        if base_words:
            base_pattern = re.compile(
                r'\b(?:' + '|'.join(re.escape(w) for w in base_words) + r')\b',
                flags=re.IGNORECASE,
            )

        # 自定义停用词保留「子串」匹配：其中包含 HTML 片段（如 "<div"）
        # 与中文短语（中文无空格分词、HTML 片段含非单词边界，词边界匹配会失效）。
        # 用大小写不敏感的正则一次性匹配，避免 "Cookie"/"Privacy Policy" 等大写变体逗漏。
        custom_words = sorted({w for w in custom_stopwords if w}, key=len, reverse=True)
        custom_pattern = None
        if custom_words:
            custom_pattern = re.compile(
                '|'.join(re.escape(w) for w in custom_words),
                flags=re.IGNORECASE,
            )

        def remove_stopwords(row):
            text = row.get(text_key, "")
            if not text:
                row[text_key] = text
                return row

            text = str(text)
            # 1) 整词删除基础英文停用词（一次性 alternation，安全且高效）
            if base_pattern is not None:
                text = base_pattern.sub('', text)
            # 2) 子串删除自定义停用词（HTML 片段 / 中文短语，大小写不敏感）
            if custom_pattern is not None:
                text = custom_pattern.sub('', text)

            # 仅折叠多余的空格/制表符，保留换行以维持段落与条款结构
            text = re.sub(r'[ \t]+', ' ', text)
            # 去除行尾多余空格
            text = re.sub(r'[ \t]+\n', '\n', text)
            row[text_key] = text
            return row

        return dataset.map(remove_stopwords)

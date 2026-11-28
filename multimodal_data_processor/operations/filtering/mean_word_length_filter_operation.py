from typing import Any, Dict, Optional

from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_nlp_backend, simple_tokenize


class MeanWordLengthFilterOperation(FilteringOperation):
    """基于平均词长度过滤文本

    根据文本的平均词长度进行过滤。支持英文（使用NLTK分词）和中文（使用jieba分词）。
    可用于过滤过短或过长词的文本，有助于控制文本质量。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "基于平均词长度过滤文本，支持中英文",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "input_text",
                "description": "待过滤文本的字段名"
            },
            "min_len": {
                "type": "number",
                "required": False,
                "default": 3,
                "description": "最小平均词长度"
            },
            "max_len": {
                "type": "number",
                "required": False,
                "default": 10,
                "description": "最大平均词长度"
            },
            "lang": {
                "type": "string",
                "required": False,
                "default": "en",
                "description": "语言：'en' 英文 或 'zh' 中文"
            }
        },
        "example": {
            "text_key": "text",
            "min_len": 3,
            "max_len": 10,
            "lang": "en"
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        text_key = self.params.get('text_key', 'input_text')
        min_len = self.params.get('min_len', 3)
        max_len = self.params.get('max_len', 10)
        lang = self.params.get('lang', 'en').lower()

        # 使用公共NLP后端
        nlp = get_nlp_backend()
        have_nltk = nlp.ensure_nltk() if lang == "en" else False
        have_jieba = nlp.ensure_jieba() if lang == "zh" else False

        def _tokenize_en(text):
            if have_nltk:
                words = nlp.word_tokenize(text.lower())
                return [word for word in words if word.isalnum()]
            else:
                return simple_tokenize(text)

        def _tokenize_zh(text):
            if have_jieba:
                return nlp.jieba_cut(text)
            else:
                return list(text)

        def mean_word_length_filter(row):
            text = row.get(text_key)
            if not text:
                return False

            if lang == "en":
                tokens = _tokenize_en(text)
            else:
                tokens = _tokenize_zh(text)

            if not tokens:
                return False

            total_chars = sum(len(word) for word in tokens)
            num_words = len(tokens)

            mean_word_length = total_chars / num_words

            return min_len <= mean_word_length <= max_len

        return dataset.filter(mean_word_length_filter)

from typing import Any, Dict, Optional

from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


def _simple_tokenize(text: str) -> list:
    return text.lower().split()


def _simple_ngrams(tokens: list, n: int) -> list:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def _calculate_repetition_ratio(ngrams: list) -> float:
    if not ngrams:
        return 0.0
    total_ngrams = len(ngrams)
    unique_ngrams = len(set(ngrams))
    return (total_ngrams - unique_ngrams) / total_ngrams


class NgramSampleFilterOperation(FilteringOperation):
    """基于N-gram重复率过滤文本

    通过计算文本中N-gram的重复率来过滤样本。高重复率通常表示低质量文本或模板化内容。
    支持英文（使用NLTK分词）和中文（单字分词）。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "基于N-gram重复率过滤文本，用于检测模板化或重复内容",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "input_text",
                "description": "待过滤文本的字段名"
            },
            "n_gram": {
                "type": "integer",
                "required": False,
                "default": 2,
                "description": "N-gram阶数"
            },
            "threshold": {
                "type": "number",
                "required": False,
                "default": 0.5,
                "description": "重复率阈值，超过该值的样本将被过滤"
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
            "n_gram": 2,
            "threshold": 0.5,
            "lang": "en"
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        def ngram_filter_batch(batch):
            text_key = self.params.get('text_key', 'input_text')
            n_gram = self.params.get('n_gram', 2)
            threshold = self.params.get('threshold', 0.5)
            lang = self.params.get('lang', 'en').lower()
            
            texts = batch.get(text_key, [])
            mask = []
            
            for text in texts:
                if not text:
                    mask.append(True)
                    continue
                
                if lang == "en":
                    tokens = _simple_tokenize(str(text))
                else:
                    tokens = list(str(text))
                
                ngrams = _simple_ngrams(tokens, n_gram)
                repetition_ratio = _calculate_repetition_ratio(ngrams)
                mask.append(repetition_ratio <= threshold)
            
            filtered_batch = {}
            for key, values in batch.items():
                if len(values) == len(mask):
                    filtered_batch[key] = [v for v, m in zip(values, mask) if m]
                else:
                    filtered_batch[key] = values
            
            return filtered_batch

        return dataset.map_batches(ngram_filter_batch, batch_size=32)

import os
import math
import pickle
from collections import Counter
from typing import Any, Dict, Optional

from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_nlp_backend, simple_tokenize, simple_ngrams


class CiderSampleFilterOperation(FilteringOperation):
    """基于CIDEr分数过滤低相似度文本

    用于图像描述任务，通过计算候选描述与参考描述之间的CIDEr分数来衡量相似度。
    CIDEr是一种专门为图像描述设计的评价指标，考虑了TF-IDF加权。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "基于CIDEr分数过滤低相似度文本，专为图像描述任务设计",
        "params": {
            "threshold": {
                "type": "number",
                "required": False,
                "default": 0.5,
                "description": "CIDEr分数阈值，低于该值的样本将被过滤"
            },
            "n": {
                "type": "integer",
                "required": False,
                "default": 4,
                "description": "n-gram最大阶数"
            },
            "sigma": {
                "type": "number",
                "required": False,
                "default": 6.0,
                "description": "高斯惩罚系数"
            },
            "df_mode": {
                "type": "string",
                "required": False,
                "default": "coco-val-df",
                "description": "文档频率模式"
            },
            "idf_path": {
                "type": "string",
                "required": False,
                "default": None,
                "description": "自定义IDF字典文件路径"
            },
            "reference_key": {
                "type": "string",
                "required": False,
                "default": "reference_text",
                "description": "参考文本的字段名"
            },
            "text_key": {
                "type": "string",
                "required": False,
                "default": "input_text",
                "description": "源文本的字段名"
            }
        },
        "example": {
            "threshold": 0.5,
            "n": 4,
            "reference_key": "reference",
            "text_key": "prediction"
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        threshold = self.params.get('threshold', 0.5)
        n = self.params.get('n', 4)
        sigma = self.params.get('sigma', 6.0)
        idf_path = self.params.get('idf_path')
        reference_key = self.params.get('reference_key', 'reference_text')
        text_key = self.params.get('text_key', 'input_text')

        # 加载IDF数据
        idf_dict, corpus_size = self._load_idf_data(idf_path)

        # 使用公共NLP后端
        nlp = get_nlp_backend()
        have_nltk = nlp.ensure_nltk()

        def _tokenize(text):
            if have_nltk:
                return nlp.word_tokenize(text.lower())
            else:
                return simple_tokenize(text)

        def _get_ngrams_count(tokens, n_val):
            if have_nltk:
                nltk_ngrams = nlp.get_ngrams()
                if nltk_ngrams:
                    return Counter(nltk_ngrams(tokens, n_val))
            # 降级方案
            return Counter(simple_ngrams(tokens, n_val))

        def _get_idf_value(ngram):
            if idf_dict and ngram in idf_dict:
                return idf_dict[ngram]
            return math.log(max(corpus_size, 1.0))

        def cider_filter(row):
            reference_text = row.get(reference_key)
            prediction_text = row.get(text_key)

            if not reference_text or not prediction_text:
                return False

            ref_tokens = _tokenize(reference_text)
            pred_tokens = _tokenize(prediction_text)

            l_ref = len(ref_tokens)
            l_pred = len(pred_tokens)

            cider_scores_per_n_gram_level = []

            for k in range(1, n + 1):
                ref_counts = _get_ngrams_count(ref_tokens, k)
                pred_counts = _get_ngrams_count(pred_tokens, k)

                dot_product = 0.0
                norm_ref = 0.0
                norm_pred = 0.0

                all_ngrams = set(ref_counts.keys()) | set(pred_counts.keys())

                for ngram in all_ngrams:
                    idf_val = _get_idf_value(ngram)

                    pred_count = pred_counts.get(ngram, 0)
                    ref_count = ref_counts.get(ngram, 0)

                    clipped_match = min(pred_count, ref_count) * (idf_val ** 2)

                    val_pred = pred_count * idf_val
                    val_ref = ref_count * idf_val

                    dot_product += clipped_match
                    norm_pred += (val_pred ** 2)
                    norm_ref += (val_ref ** 2)

                norm_pred = math.sqrt(norm_pred)
                norm_ref = math.sqrt(norm_ref)

                if norm_pred > 0 and norm_ref > 0:
                    score_k = dot_product / (norm_pred * norm_ref)
                else:
                    score_k = 0.0

                cider_scores_per_n_gram_level.append(score_k)

            if cider_scores_per_n_gram_level:
                avg_score = sum(cider_scores_per_n_gram_level) / len(cider_scores_per_n_gram_level)
            else:
                avg_score = 0.0
            penalty = math.exp(-(l_pred - l_ref) ** 2 / (2 * sigma ** 2))

            final_cider_score = avg_score * penalty

            return final_cider_score >= threshold

        return dataset.filter(cider_filter)

    def _load_idf_data(self, idf_path):
        default_size = 100000

        if idf_path and os.path.exists(idf_path):
            try:
                with open(idf_path, 'rb') as f:
                    data = pickle.load(f, encoding='latin1')

                if isinstance(data, tuple) and len(data) == 2:
                    return data[0], int(data[1])
                elif isinstance(data, dict):
                    if data:
                        max_idf = max(data['df'].values())
                        try:
                            estimated_N = int(math.exp(max_idf))
                            return data, estimated_N
                        except:
                            return data, default_size
                    else:
                        return data, default_size
                else:
                    return None, default_size
            except Exception:
                return None, default_size
        else:
            return None, default_size

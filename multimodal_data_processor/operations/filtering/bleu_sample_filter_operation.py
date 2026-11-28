from typing import Any, Dict

from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_nlp_backend, simple_tokenize


class BleuSampleFilterOperation(FilteringOperation):
    """基于BLEU分数过滤低相似度文本

    用于评估文本质量，通过计算源文本与参考文本之间的BLEU分数来衡量二者的相似度。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "基于BLEU分数过滤低相似度文本，用于评估翻译或文本生成的准确性和流畅性",
        "params": {
            "n_grams": {
                "type": "integer",
                "required": False,
                "default": 1,
                "description": "n-gram阶数，用于计算BLEU分数"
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
            },
            "threshold": {
                "type": "number",
                "required": False,
                "default": 0.5,
                "description": "BLEU分数阈值，低于该值的样本将被过滤"
            }
        },
        "example": {
            "n_grams": 1,
            "reference_key": "reference",
            "text_key": "text",
            "threshold": 0.9
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        n_grams = self.params.get('n_grams', 1)
        reference_key = self.params.get('reference_key', 'reference_text')
        text_key = self.params.get('text_key', 'input_text')
        threshold = self.params.get('threshold', 0.5)

        # 使用公共NLP后端
        nlp = get_nlp_backend()
        have_nltk = nlp.ensure_nltk()

        def bleu_filter(row):
            reference = row.get(reference_key)
            prediction = row.get(text_key)

            if not reference or not prediction:
                return False

            if have_nltk:
                try:
                    reference_tokens = nlp.word_tokenize(str(reference))
                    prediction_tokens = nlp.word_tokenize(str(prediction))
                except Exception:
                    reference_tokens = simple_tokenize(str(reference))
                    prediction_tokens = simple_tokenize(str(prediction))

                if not reference_tokens or not prediction_tokens:
                    return False

                try:
                    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
                    smoothie = SmoothingFunction().method4
                    weights = tuple([1.0 / n_grams] * n_grams)
                    bleu_score = sentence_bleu(
                        [reference_tokens],
                        prediction_tokens,
                        weights=weights,
                        smoothing_function=smoothie,
                    )
                except Exception:
                    bleu_score = 0.0

                return bleu_score >= threshold
            else:
                # 降级方案：使用简单分词
                ref_tokens = simple_tokenize(str(reference))
                pred_tokens = simple_tokenize(str(prediction))
                if not ref_tokens or not pred_tokens:
                    return False
                matches = sum(1 for w in pred_tokens if w in ref_tokens)
                score = matches / max(len(pred_tokens), 1)
                return score >= threshold

        return dataset.filter(bleu_filter)

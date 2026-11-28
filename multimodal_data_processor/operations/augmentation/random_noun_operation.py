import random
from typing import Any, Dict, Optional

from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_nlp_backend


class RandomNounAugmentationOperation(AugmentationOperation):
    """随机名词替换增强

    随机选择文本中的名词，并用其同义词进行替换。这可以增加文本多样性，
    同时保持语义一致性。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "随机选择文本中的名词并用同义词替换",
        "params": {
            "text_key": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "输入文本的字段名"
            },
            "replacement_prob": {
                "type": "number",
                "required": False,
                "default": 0.5,
                "description": "名词替换概率"
            }
        },
        "example": {
            "text_key": "text",
            "replacement_prob": 0.5
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        text_key = self.params.get('text_key', 'text')
        replacement_prob = self.params.get('replacement_prob', 0.5)

        # 使用公共NLP后端
        nlp = get_nlp_backend()
        have_nltk = nlp.ensure_nltk()

        def get_noun_synonyms(word):
            """获取名词的同义词"""
            if not have_nltk:
                return []

            wordnet = nlp.get_wordnet()
            if not wordnet:
                return []

            synonyms = set()
            for syn in wordnet.synsets(word, pos=wordnet.NOUN):
                for lemma in syn.lemmas():
                    synonym = lemma.name().replace('_', ' ')
                    if synonym.lower() != word.lower():
                        synonyms.add(synonym)
            return list(synonyms)

        def augment_text(row):
            text = row.get(text_key, "")
            if not text:
                row['output_text'] = text
                return row

            if have_nltk:
                tokens = nlp.word_tokenize(str(text))
                tagged_words = nlp.pos_tag(tokens)
            else:
                # 降级方案
                row['output_text'] = str(text)
                return row

            result_words = []

            for word, tag in tagged_words:
                # 检查是否为名词 (NN, NNS, NNP, NNPS)
                if tag.startswith('NN') and random.random() < replacement_prob:
                    synonyms = get_noun_synonyms(word)

                    if synonyms:
                        replacement = random.choice(synonyms)
                        result_words.append(replacement)
                    else:
                        result_words.append(word)
                else:
                    result_words.append(word)

            row['output_text'] = ' '.join(result_words).replace(" ,", ",").replace(" .", ".")
            return row

        return dataset.map(augment_text)

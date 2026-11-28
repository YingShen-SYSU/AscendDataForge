import os
import nltk
from nltk.util import ngrams as nltk_ngrams
from collections import Counter
import jieba

try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt', quiet=True)

from utils.op_util import Filter

class Ngram_Sample_Filter(Filter):

    def __init__(
        self,
        text_key="input_text",
        n_gram=2,
        threshold=0.5,
        lang="en",
        operator_name="ngram_sample_filter",
        accelerator="cpu",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.text_key = text_key
        self.n_gram = n_gram
        self.threshold = threshold
        self.lang = lang.lower()

        if self.lang not in ["en", "zh"]:
            raise ValueError("Language must be 'en' for English or 'zh' for Chinese.")

    def _tokenize_en(self, text):
        return nltk.word_tokenize(text.lower())

    def _tokenize_zh(self, text):
        return list(text)

    def _get_ngrams(self, tokens, n):
        if len(tokens) < n:
            return []
        return list(nltk_ngrams(tokens, n))

    def _calculate_repetition_ratio(self, ngrams):
        if not ngrams:
            return 0.0
        total_ngrams = len(ngrams)
        unique_ngrams = len(set(ngrams))
        return (total_ngrams - unique_ngrams) / total_ngrams

    def process(self, instance):

        text = instance.get(self.text_key)
        if not text:
            return True

        if self.lang == "en":
            tokens = self._tokenize_en(text)
        else:
            tokens = self._tokenize_zh(text)

        ngrams = self._get_ngrams(tokens, self.n_gram)
        repetition_ratio = self._calculate_repetition_ratio(ngrams)

        return repetition_ratio <= self.threshold

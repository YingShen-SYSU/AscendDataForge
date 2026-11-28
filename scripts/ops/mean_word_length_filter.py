import os
import nltk
import jieba

try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt', quiet=True)

from utils.op_util import Filter

class Mean_Word_Length_Filter(Filter):

    def __init__(
        self,
        text_key="input_text",
        min_len=3,
        max_len=10,
        lang="en",
        operator_name="mean_word_length_filter",
        accelerator="cpu",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.text_key = text_key
        self.min_len = min_len
        self.max_len = max_len
        self.lang = lang.lower()

        if self.lang not in ["en", "zh"]:
            raise ValueError("Language must be 'en' for English or 'zh' for Chinese.")

    def _tokenize_en(self, text):
        words = nltk.word_tokenize(text.lower())
        return [word for word in words if word.isalnum()]

    def _tokenize_zh(self, text):
        return list(jieba.cut(text))

    def process(self, instance):
        
        text = instance.get(self.text_key)
        if not text:
            return False

        if self.lang == "en":
            tokens = self._tokenize_en(text)
        else:
            tokens = self._tokenize_zh(text)

        if not tokens:
            return False

        total_chars = sum(len(word) for word in tokens)
        num_words = len(tokens)

        mean_word_length = total_chars / num_words

        return self.min_len <= mean_word_length <= self.max_len

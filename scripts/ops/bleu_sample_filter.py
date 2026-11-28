import os
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
try:
    nltk.data.find('tokenizers/punkt')
except (nltk.downloader.LookupError, nltk.downloader.DownloadError):
    nltk.download('punkt', quiet=True)

from utils import Filter

class Bleu_Sample_Filter(Filter):

    def __init__(
        self,
        n_grams=1,
        reference_key="reference_text",
        text_key="input_text",
        threshold=0.5,
        operator_name="bleu_sample_filter",
        accelerator="cpu",
        *args,
        **kwargs,
    ):

        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.n_grams = n_grams
        self.reference_key = reference_key
        self.text_key = text_key
        self.threshold = threshold

    def process(self, instance):

        reference = instance.get(self.reference_key)
        prediction = instance.get(self.text_key)
        
        if not reference or not prediction:
            return False
        
        reference_tokens = nltk.word_tokenize(reference)
        prediction_tokens = nltk.word_tokenize(prediction)
        
        if not reference_tokens or not prediction_tokens:
            return False
        
        smoothie = SmoothingFunction().method4
        weights = tuple([1.0 / self.n_grams] * self.n_grams)
        bleu_score = sentence_bleu(
            [reference_tokens],
            prediction_tokens,
            weights=weights,
            smoothing_function=smoothie,
        )
        
        return bleu_score >= self.threshold
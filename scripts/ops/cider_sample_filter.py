import os
import math
import pickle
from collections import Counter
import nltk
from nltk.util import ngrams as nltk_ngrams

try:
    nltk.data.find('tokenizers/punkt')
except (nltk.downloader.LookupError, nltk.downloader.DownloadError):
    nltk.download('punkt', quiet=True)

from utils.op_util import Filter

class Cider_Sample_Filter(Filter):

    def __init__(
        self,
        threshold=0.5,
        n=4,
        sigma=6.0,
        df_mode="coco-val-df",
        idf_path=None,
        reference_key="reference_text",
        text_key="input_text",
        operator_name="cider_sample_filter",
        accelerator="cpu",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.threshold = threshold
        self.n = n
        self.sigma = sigma
        self.df_mode = df_mode
        self.idf_path = idf_path
        self.reference_key = reference_key
        self.text_key = text_key
        self.idf_dict, self.corpus_size = self._load_idf_data()

    def _load_idf_data(self):
        default_size = 100000

        if self.idf_path and os.path.exists(self.idf_path):
            try:
                with open(self.idf_path, 'rb') as f:
                    data = pickle.load(f, encoding='latin1')
                
                print(f"Loaded IDF data from {self.idf_path}")

                if isinstance(data, tuple) and len(data) == 2:
                    return data[0], int(data[1])
                    
                elif isinstance(data, dict):
                    if data:
                        max_idf = max(data['df'].values())
                        try:
                            estimated_N = int(math.exp(max_idf))
                            print(f"Estimated corpus size from IDF values: {estimated_N}")
                            return data, estimated_N
                        except:
                            return data, default_size
                    else:
                        return data, default_size
                else:
                    print(f"Unknown pickle format. Expected dict or tuple. Using default size.")
                    return None, default_size

            except Exception as e:
                print(f"Error loading IDF dictionary from {self.idf_path}: {e}. Will use default IDF values.")
                return None, default_size
        else:
            print(f"IDF path not provided or file not found at {self.idf_path}. Will use default IDF values.")
            return None, default_size

    def _tokenize(self, text):
        return nltk.word_tokenize(text.lower())

    def _get_ngrams_count(self, tokens, n):
        return Counter(nltk_ngrams(tokens, n))

    def _get_idf_value(self, ngram):
        if self.idf_dict and ngram in self.idf_dict:
            return self.idf_dict[ngram]
        
        return math.log(max(self.corpus_size, 1.0))

    def process(self, instance):
        
        reference_text = instance.get(self.reference_key)
        prediction_text = instance.get(self.text_key)

        if not reference_text or not prediction_text:
            return False

        ref_tokens = self._tokenize(reference_text)
        pred_tokens = self._tokenize(prediction_text)
        
        l_ref = len(ref_tokens)
        l_pred = len(pred_tokens)

        cider_scores_per_n_gram_level = []

        for k in range(1, self.n + 1):
            ref_counts = self._get_ngrams_count(ref_tokens, k)
            pred_counts = self._get_ngrams_count(pred_tokens, k)

            dot_product = 0.0
            norm_ref = 0.0
            norm_pred = 0.0
            
            all_ngrams = set(ref_counts.keys()) | set(pred_counts.keys())

            for ngram in all_ngrams:
                idf_val = self._get_idf_value(ngram)
                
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
        penalty = math.exp(-(l_pred - l_ref)**2 / (2 * self.sigma**2))
        
        final_cider_score = avg_score * penalty

        return final_cider_score >= self.threshold

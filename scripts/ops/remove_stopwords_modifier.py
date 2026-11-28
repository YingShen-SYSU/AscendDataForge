import nltk
from nltk.corpus import stopwords

from utils import Modifier

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class Remove_Stopwords_Modifier(Modifier):

    def __init__(
        self,
        operator_name="remove_stopwords_modifier",
        accelerator="cpu",
        text_key="text_path",
        custom_stopwords=[],
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.text_key = text_key
        self.base_stopwords = set(stopwords.words('english'))

        self.stopwords = self.base_stopwords.copy()
        if len(custom_stopwords) > 0:
            self.stopwords.update(set(custom_stopwords))


    def process(self, instance):

        if not self.accelerator == "cpu":
            raise ValueError(f"Only need cpu for {self.operator_name}.")

        tokens = instance[self.text_key].split()
        filtered_tokens = [word for word in tokens if word.lower() not in self.stopwords]

        instance["output_text"] = ' '.join(filtered_tokens)

        return instance
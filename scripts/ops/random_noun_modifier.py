import nltk
import random
from nltk import pos_tag, word_tokenize
from nltk.corpus import wordnet

from utils import Modifier

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')


class Random_Noun_Modifier(Modifier):

    def __init__(
        self,
        replacement_prob=0.5,
        operator_name="random_noun_modifier",
        accelerator="cpu",
        text_key="text_path",
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.text_key = text_key
        self.replacement_prob = replacement_prob


    def get_noun_synonyms(self, word):
        """Obtain synonyms for nouns"""
        synonyms = set()
        
        for syn in wordnet.synsets(word, pos=wordnet.NOUN):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym.lower() != word.lower():
                    synonyms.add(synonym)
        
        return list(synonyms)


    def process(self, instance):

        if not self.accelerator == "cpu":
            raise ValueError(f"Only need cpu for {self.operator_name}.")

        tokens = word_tokenize(instance[self.text_key])
        tagged_words = pos_tag(tokens)
        
        result_words = []
        
        for word, tag in tagged_words:
            # Check if it is a noun (NN, NNS, NNP, NNPS)
            if tag.startswith('NN') and random.random() < self.replacement_prob:

                synonyms = self.get_noun_synonyms(word)
                
                if synonyms:  

                    replacement = random.choice(synonyms)
                    result_words.append(replacement)
                else:
                    result_words.append(word)
            else:
                result_words.append(word)
        
        instance["output_text"] = ' '.join(result_words).replace(" ,", ",").replace(" .", ".")

        return instance
        
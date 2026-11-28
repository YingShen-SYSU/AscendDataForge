import re
from utils import Modifier

import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _ensure_nltk(pkg: str):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        nltk.download(pkg)


def _ensure_resources(for_lemma: bool):
    if not for_lemma:
        return

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        _ensure_nltk("wordnet")
    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        _ensure_nltk("omw-1.4")

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        _ensure_nltk("punkt")

    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        _ensure_nltk("averaged_perceptron_tagger_eng")
        try:
            nltk.data.find("taggers/averaged_perceptron_tagger")
        except LookupError:
            _ensure_nltk("averaged_perceptron_tagger")


def _wn_pos(treebank_tag: str):
    if not treebank_tag:
        return wordnet.NOUN
    c = treebank_tag[0].upper()
    if c == "J":
        return wordnet.ADJ
    if c == "V":
        return wordnet.VERB
    if c == "R":
        return wordnet.ADV
    return wordnet.NOUN


class Stemming_Lemmatization_Modifier(Modifier):
    """
    mode:
      - "stem": PorterStemmer
      - "lemma": WordNetLemmatizer + POS tagging（严格词形还原）
    """

    def __init__(
        self,
        text_key: str = "text",
        mode: str = "stem",
        operator_name: str = "stemming_lemmatization_modifier",
        accelerator: str = "cpu",
        *args,
        **kwargs,
    ):
        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)
        self.text_key = text_key
        self.mode = mode.lower().strip()

        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

        _ensure_resources(for_lemma=(self.mode == "lemma"))

    def _stem(self, w: str) -> str:
        out = self.stemmer.stem(w)
        if w[:1].isupper():
            out = out[:1].upper() + out[1:]
        return out

    def _lemma(self, w: str, pos_tag: str) -> str:
        out = self.lemmatizer.lemmatize(w.lower(), pos=_wn_pos(pos_tag))
        if w[:1].isupper():
            out = out[:1].upper() + out[1:]
        return out

    def process(self, instance: dict):
        text = instance.get(self.text_key, "")
        text = "" if text is None else str(text)

        words = _WORD_RE.findall(text)
        if not words:
            instance[self.text_key] = text
            return instance

        if self.mode == "lemma":
            try:
                tags = nltk.pos_tag(words)
            except LookupError:
                _ensure_resources(for_lemma=True)
                tags = nltk.pos_tag(words)

            it = iter(tags)

            def repl(m):
                w, tag = next(it)
                return self._lemma(w, tag)

            text = _WORD_RE.sub(repl, text)
        else:
            text = _WORD_RE.sub(lambda m: self._stem(m.group(0)), text)

        instance[self.text_key] = text
        return instance

import re
from utils import Modifier

_PUNC_RUN_RE = re.compile(r"([!！?？,，。\.、;；:：])\1{1,}")
_MULTI_DOTS_RE = re.compile(r"\.{2,}")
_SPACE_RE = re.compile(r"\s+")
o
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(\s+\1\b){1,}", flags=re.IGNORECASE)

_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")  


class Remove_Repetitions_Punctuation_Modifier(Modifier):
    def __init__(
        self,
        text_key: str = "text",
        keep_repeat_char: int = 2,  
        operator_name: str = "remove_repetitions_punctuation_modifier",
        accelerator: str = "cpu",
        *args,
        **kwargs,
    ):
        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)
        self.text_key = text_key
        self.keep_repeat_char = int(keep_repeat_char)

    def process(self, instance: dict):
        text = instance.get(self.text_key, "")
        text = "" if text is None else str(text)

        text = _PUNC_RUN_RE.sub(r"\1", text)
        text = _MULTI_DOTS_RE.sub("...", text)

        text = _SPACE_RE.sub(" ", text).strip()

        text = _REPEAT_WORD_RE.sub(r"\1", text)

        if self.keep_repeat_char >= 1:
            text = _REPEAT_CHAR_RE.sub(lambda m: m.group(1) * self.keep_repeat_char, text)

        instance[self.text_key] = text
        return instance

from typing import Iterable, List
from utils import Filter


class Special_Char_Filter(Filter):
    """Filter samples containing any special characters."""
    def __init__(
        self,
        special_chars: Iterable[str] = ("<", ">", "`", "/"),
        operator_name: str = "special_char_filter",
        accelerator: str = "cpu",
        text_key: str = "text",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)
        self.operator_name = operator_name
        self.text_key = text_key
        self.special_chars = list(special_chars)

    def process(self, instance):
        text = instance.get(self.text_key, "")
        if text is None:
            return False
        text = str(text)

        for ch in self.special_chars:
            if ch and (ch in text):
                return False
        return True

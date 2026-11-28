import re
from typing import Iterable, Callable, Optional, List
from utils import Filter


def _default_tokenize_en(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", (text or "").lower())


class Blocklist_Filter(Filter):
    """Filter samples that hit too many blocklisted terms.

    - match_mode='substring': count keywords that appear as substrings in text
    - match_mode='token': count tokens that exactly match keywords (English-friendly)
    If tokenizer is provided, it will be used for match_mode='token'.
    """
    def __init__(
        self,
        blocklist: Iterable[str],
        max_hits: int = 0,
        match_mode: str = "substring",
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        case_insensitive: bool = True,
        operator_name: str = "blocklist_filter",
        accelerator: str = "cpu",
        text_key: str = "text",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)
        self.operator_name = operator_name
        self.text_key = text_key

        self.max_hits = int(max_hits)
        self.match_mode = match_mode
        self.tokenizer = tokenizer
        self.case_insensitive = bool(case_insensitive)

        bl = list(blocklist) if blocklist is not None else []
        if self.case_insensitive:
            bl = [str(x).lower() for x in bl]
        else:
            bl = [str(x) for x in bl]
        self.blocklist = bl
        self.blockset = set(bl)

    def process(self, instance):
        text = instance.get(self.text_key, "")
        if text is None:
            return False
        text = str(text)
        t = text.lower() if self.case_insensitive else text

        hits = 0
        if len(self.blocklist) == 0:
            return True

        if self.match_mode == "token":
            tokens = self.tokenizer(t) if self.tokenizer is not None else _default_tokenize_en(t)
            for tok in tokens:
                if tok in self.blockset:
                    hits += 1
                    if hits > self.max_hits:
                        return False
            return True

        # substring (default)
        for kw in self.blocklist:
            if kw and (kw in t):
                hits += 1
                if hits > self.max_hits:
                    return False
        return True

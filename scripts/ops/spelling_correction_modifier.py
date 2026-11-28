import os
import urllib.request
import importlib.resources

from utils import Modifier
from symspellpy import SymSpell


_DEFAULT_DICT_URL = (
    "https://raw.githubusercontent.com/mammothb/symspellpy/master/"
    "symspellpy/frequency_dictionary_en_82_765.txt"
)

_FALLBACK = {
    "teh": "the",
    "adress": "address",
    "wierd": "weird",
    "definately": "definitely",
    "recieve": "receive",
}


def _ensure_dictionary_file(dictionary_path: str) -> str:
    if os.path.exists(dictionary_path):
        return dictionary_path
    os.makedirs(os.path.dirname(dictionary_path) or ".", exist_ok=True)
    urllib.request.urlretrieve(_DEFAULT_DICT_URL, dictionary_path)
    return dictionary_path


class Spelling_Correction_Modifier(Modifier):

    def __init__(
        self,
        text_key: str = "text",
        max_dictionary_edit_distance: int = 2,
        max_edit_distance: int = 2,
        prefix_length: int = 7,
        dictionary_path: str | None = None,
        operator_name: str = "spelling_correction_modifier",
        accelerator: str = "cpu",
        *args,
        **kwargs,
    ):
        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)
        self.text_key = text_key

        self.max_dictionary_edit_distance = int(max_dictionary_edit_distance)
        self.max_edit_distance = int(max_edit_distance)
        if self.max_edit_distance > self.max_dictionary_edit_distance:
            self.max_edit_distance = self.max_dictionary_edit_distance

        self.sym_spell = SymSpell(
            max_dictionary_edit_distance=self.max_dictionary_edit_distance,
            prefix_length=int(prefix_length),
        )

        if dictionary_path:
            dictionary_path = _ensure_dictionary_file(dictionary_path)
        else:
            dictionary_path = str(
                importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
            )

        loaded = self.sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)
        if not loaded:
            raise RuntimeError(f"Failed to load SymSpell dictionary from: {dictionary_path}")

    def process(self, instance: dict):
        text = instance.get(self.text_key, "")
        text = "" if text is None else str(text)

        lowered = text.lower()
        for k, v in _FALLBACK.items():
            lowered = lowered.replace(k, v)

        suggestions = self.sym_spell.lookup_compound(lowered, max_edit_distance=self.max_edit_distance)
        corrected = suggestions[0].term if suggestions else lowered

        if text[:1].isupper() and corrected:
            corrected = corrected[:1].upper() + corrected[1:]

        instance[self.text_key] = corrected
        return instance

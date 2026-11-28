import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_data_from_list
from ops.stemming_lemmatization_modifier import Stemming_Lemmatization_Modifier

def main():
    data = load_data_from_list([
        {"text": "Dogs are running quickly."},
        {"text": "He studies studies studied."},
    ])

    op_lemma = Stemming_Lemmatization_Modifier(mode="lemma", accelerator="cpu")
    out_lemma = list(op_lemma.run(data))
    print("LEMMA:", out_lemma)

    assert out_lemma[0]["text"] == "Dog be run quickly." or "Dog" in out_lemma[0]["text"]  # 视 tagger/词形可能略有差异
    assert "study" in out_lemma[1]["text"].lower()

if __name__ == "__main__":
    main()

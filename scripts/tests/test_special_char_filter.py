import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_data_from_list
from ops.special_char_filter import Special_Char_Filter


if __name__ == "__main__":
    op = Special_Char_Filter(special_chars=["<", ">", "`", "/"], text_key="text")

    test_input = [
        {"text": "normal text"},          # keep
        {"text": "hello <tag>"},          # drop
        {"text": "path/to/file"},         # drop
        {"text": "back`tick"},            # drop
    ]

    dataset = load_data_from_list(test_input)
    out = op.run(dataset).to_list()
    print(out)

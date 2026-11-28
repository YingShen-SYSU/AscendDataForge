import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.blocklist_filter import Blocklist_Filter


if __name__ == "__main__":
    op = Blocklist_Filter(blocklist=["bad", "evil"], max_hits=0, match_mode="token", text_key="text")

    test_input = [
        {"text": "this is bad"},          # drop
        {"text": "this is good"},         # keep
        {"text": "BAD things happen"},    # drop (case-insensitive)
        {"text": "evil bad good"},        # drop (hits>0)
    ]

    dataset = load_data_from_list(test_input)
    out = op.run(dataset).to_list()
    print(out)

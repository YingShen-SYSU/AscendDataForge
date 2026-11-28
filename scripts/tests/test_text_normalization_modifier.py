import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.text_normalization_modifier import Text_Normalization_Modifier

def main():
    data = load_data_from_list([
        {"text": "Date: 02/03/2026, price: $50"},
        {"text": "We met on January 5, 2024 and paid $50.00."},
        {"text": "No change here."},
    ])
    op = Text_Normalization_Modifier(text_key="text", accelerator="cpu")
    out = list(op.run(data))

    assert out[0]["text"] == "Date: 2026-02-03, price: 50 USD"
    assert out[1]["text"] == "We met on 2024-01-05 and paid 50.00 USD."
    assert out[2]["text"] == "No change here."
    print(out)

if __name__ == "__main__":
    main()

import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.remove_repetitions_punctuation_modifier import Remove_Repetitions_Punctuation_Modifier

def main():
    data = load_data_from_list([
        {"text": "Hello!!!   world???"},
        {"text": "hello hello hello  world"},
        {"text": "哈哈哈哈哈哈！！！我来了。。。"},
    ])

    op = Remove_Repetitions_Punctuation_Modifier(text_key="text", keep_repeat_char=2, accelerator="cpu")
    out = op.run(data)

    res = list(out)
    assert res[0]["text"] == "Hello! world?"
    assert res[1]["text"].lower() == "hello world"
    assert "哈哈" in res[2]["text"] and "哈哈哈" not in res[2]["text"]  # 被折叠到2个
    print(res)

if __name__ == "__main__":
    main()

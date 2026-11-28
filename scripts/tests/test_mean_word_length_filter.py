import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset_util import load_data_from_list
from ops.mean_word_length_filter import Mean_Word_Length_Filter


if __name__ == "__main__":
    print("Running Mean_Word_Length_Filter tests...")

    op_en = Mean_Word_Length_Filter(
        text_key="text",
        min_len=3,
        max_len=6,
        lang="en",
    )
    test_input_en = [
        {"text": "apple banana cherry"},
        {"text": "I am short."},
        {"text": "supercalifragilisticexpialidocious"}
    ]
    dataset_en = load_data_from_list(test_input_en)
    filtered_dataset_en = op_en.run(dataset_en)
    print("\nMean Word Length Test - English:")
    print(filtered_dataset_en.to_list())

    op_zh = Mean_Word_Length_Filter(
        text_key="text",
        min_len=1.5,
        max_len=3.0,
        lang="zh",
    )
    test_input_zh = [
        {"text": "今天天气真好"}, 
        {"text": "我爱北京天安门"},
        {"text": "你"}
    ]
    dataset_zh = load_data_from_list(test_input_zh)
    filtered_dataset_zh = op_zh.run(dataset_zh)
    print("\nMean Word Length Test - Chinese:")
    print(filtered_dataset_zh.to_list())
    print("\nAll Mean_Word_Length_Filter tests finished.")

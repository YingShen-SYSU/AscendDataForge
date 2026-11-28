import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset_util import load_data_from_list
from ops.ngram_sample_filter import Ngram_Sample_Filter


if __name__ == "__main__":
    print("Running Ngram_Sample_Filter tests...")

    op_en = Ngram_Sample_Filter(
        text_key="text",
        n_gram=2,
        threshold=0.2,
        lang="en",
    )
    test_input_en = [
        {"text": "This is a unique sentence."},
        {"text": "The quick brown fox jumps over the lazy dog."},
        {"text": "test test test test."}
    ]
    dataset_en = load_data_from_list(test_input_en)
    filtered_dataset_en = op_en.run(dataset_en)
    print("\nNgram Sample Filter Test - English:")
    print(filtered_dataset_en.to_list())

    op_zh = Ngram_Sample_Filter(
        text_key="text",
        n_gram=2,
        threshold=0.2,
        lang="zh",
    )
    test_input_zh = [
        {"text": "你好世界。"},
        {"text": "今天天气真好。"},
        {"text": "好好好好好。"}
    ]
    dataset_zh = load_data_from_list(test_input_zh)
    filtered_dataset_zh = op_zh.run(dataset_zh)
    print("\nNgram Sample Filter Test - Chinese:")
    print(filtered_dataset_zh.to_list())

    print("\nAll Ngram_Sample_Filter tests finished.")

import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils.dataset_util import load_data_from_list
from ops.cider_sample_filter import Cider_Sample_Filter


if __name__ == "__main__":

    op = Cider_Sample_Filter(
        threshold=0.5,
        reference_key="reference_text",
        text_key="input_text",
        idf_path=os.path.join(base_root, "files/coco-val-df.p"),
    )

    test_input = [
        {"reference_text": "A cat is sitting on the mat.", "input_text": "The cat is on the mat."},
        {"reference_text": "A dog is running in the park.", "input_text": "A big dog runs fast."},
        {"reference_text": "A small bird sings in the tree.", "input_text": "The bird flies high."},
        {"reference_text": "The quick brown fox jumps over the lazy dog.", "input_text": "A cat is sleeping."},
        {"reference_text": "The sun is shining brightly.", "input_text": "Sun is shining brightly."},
    ]
    dataset = load_data_from_list(test_input)
    filtered_dataset = op.run(dataset)

    print("\nCider Sample Evaluator Test:")
    print(filtered_dataset.to_list())
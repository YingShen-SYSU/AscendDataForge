import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset_util import load_data_from_list
from ops.bleu_sample_filter import Bleu_Sample_Filter


if __name__ == "__main__":
    print("Running Bleu_Sample_Evaluator tests...")

    op = Bleu_Sample_Filter(
        n_grams=1,
        reference_key="reference",
        text_key="text",
        threshold=0.9,
    )
    test_input = [
        {
            "reference": "The quick brown fox jumps over the lazy dog.",
            "text": "The quick brown fox jumps over the lazy dog.",
        },
        {
            "reference": "The quick brown fox jumps over the lazy dog.",
            "text": "The cat sat on the mat.",
        }
    ]
    dataset = load_data_from_list(test_input)
    filtered_dataset = op.run(dataset)
    print("\nBleu Sample Evaluator Test:")
    print(filtered_dataset.to_list())

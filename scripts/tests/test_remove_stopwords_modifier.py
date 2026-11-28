import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_data_from_list
from ops.remove_stopwords_modifier import Remove_Stopwords_Modifier


if __name__ == "__main__":

    op = Remove_Stopwords_Modifier(
        custom_stopwords = ["iiiiii", "ooooo"], # Custom stop words outside the default vocabulary
    )

    test_input = [
        {op.text_key: "This is a test!"},
        {op.text_key: "xyxyxcnqioe qqqqcneqwio iiiiii ii caasva ooooo is test."}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
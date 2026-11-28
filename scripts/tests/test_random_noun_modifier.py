import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_data_from_list
from ops.random_noun_modifier import Random_Noun_Modifier


if __name__ == "__main__":

    op = Random_Noun_Modifier(
        replacement_prob = 0.8, # The probability of randomly replacing nouns
    )

    test_input = [
        {op.text_key: "The quick brown fox jumps over the lazy dog."},
        {op.text_key: "A cat is sitting on the mat near the house."},
        {op.text_key: "John drives his car to work every morning."},
        {op.text_key: "The student read an interesting book in the library."},
    ]
        

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
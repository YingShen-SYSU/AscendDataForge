import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.image_random_flip_modifier import Image_Random_Flip_Modifier


if __name__ == "__main__":

    op = Image_Random_Flip_Modifier(
        flip_horizontal_prob=0.3,
        flip_vertical_prob=0.6,
        rotation_prob=0.6,
        num_crops=5,
        output_folder="../output/flip_images"
    )

    test_input = [
        {op.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.image_canny_modifier import Image_Canny_Modifier


if __name__ == "__main__":

    op = Image_Canny_Modifier(
        low_threshold=60,
        high_threshold=100,
        output_folder="../output/",
    )

    test_input = [
        {op.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
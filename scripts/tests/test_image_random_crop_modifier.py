import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.image_random_crop_modifier import Image_Random_Crop_Modifier


if __name__ == "__main__":

    op = Image_Random_Crop_Modifier(
        min_scale=0.3,
        max_scale=0.6,
        aspect_ratio_range=[0.75, 1.33],
        num_crops=5,
        output_folder="../output/crop_images"
    )

    test_input = [
        {op.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.image_captioning_modifier import Image_Captioning_Mapper


if __name__ == "__main__":

    op = Image_Captioning_Mapper(
        model_path="Salesforce/blip-image-captioning-base",
        accelerator="cpu",
    )

    test_input = [
        {op.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
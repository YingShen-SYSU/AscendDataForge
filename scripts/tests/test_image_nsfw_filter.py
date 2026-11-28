import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.image_nsfw_filter import Image_Nsfw_Filter


if __name__ == "__main__":

    op = Image_Nsfw_Filter(
        model_path="Falconsai/nsfw_image_detection",
        threshold=0.5,
        accelerator="cpu",
    )

    test_input = [
        {op.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
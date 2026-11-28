import sys
import os

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils import load_data_from_list
from ops.video_resize_aspect_ratio_modifier import Video_Resize_Aspect_Ratio_Modifier


if __name__ == "__main__":

    op = Video_Resize_Aspect_Ratio_Modifier(
        target_aspect_ratio_range=[1.0, 1.1],
        output_folder="../output/"
    )

    test_input = [
        {op.video_key: os.path.join(base_root, "files/video1.mp4")},
        {op.video_key: os.path.join(base_root, "files/video2.mp4")}
    ]

    dataset = load_data_from_list(test_input)

    test_output = op.run(dataset)

    print(test_output.to_list())
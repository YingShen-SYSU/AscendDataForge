import sys
import os
import shutil

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils.dataset_util import load_data_from_list
from ops.image_size_filter import Image_Size_Filter

if __name__ == "__main__":
    print("Running Image_Size_Filter tests...")
    op_bytes = Image_Size_Filter(
        min_size=120, max_size=180, size_unit="kb"
    )
    
    test_input = [
        {op_bytes.image_key: os.path.join(base_root, "files/img1.png")},
        {op_bytes.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op_bytes.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]
    ds = load_data_from_list(test_input)
    res = op_bytes.run(ds).to_list()
    print("Image Path:", [x['image_path'] for x in res])

    print("All Image_Size_Filter tests finished.")
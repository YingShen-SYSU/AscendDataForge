import sys
import os
import shutil
from PIL import Image

base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_root)

from utils.dataset_util import load_data_from_list
from ops.image_aspect_ratio_filter import Image_Aspect_Ratio_Filter

if __name__ == "__main__":
    print("Running Image_Aspect_Ratio_Filter tests (Ratio Mode)...")
    op_default = Image_Aspect_Ratio_Filter(
        min_ratio=0.333, 
        max_ratio=1.0,   
    )
    
    test_input = [
        {op_default.image_key: os.path.join(base_root, "files/img1.png")},
        {op_default.image_key: os.path.join(base_root, "files/img2.jpg")},
        {op_default.image_key: os.path.join(base_root, "files/img3.jpg")}
    ]
    ds = load_data_from_list(test_input)
    res = op_default.run(ds).to_list()
    print("Image path:", [x['image_path'] for x in res]) 
    print("\nAll tests finished.")
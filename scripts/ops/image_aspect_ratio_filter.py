import os
from PIL import Image
from utils.op_util import Filter
import numpy as np

class Image_Aspect_Ratio_Filter(Filter):
    def __init__(
        self,
        image_key="image_path",
        min_ratio=0.333, 
        max_ratio=3.0,   
        any_or_all="any",
        operator_name="image_aspect_ratio_filter",
        accelerator="cpu",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)
        
        self.image_key = image_key
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.any_or_all = any_or_all.lower()

        if self.any_or_all not in ["any", "all"]:
            raise ValueError(f"any_or_all parameter must be 'any' or 'all', got {any_or_all}")

    def compute_aspect_ratio(self, image_path):
        if not image_path or not os.path.exists(image_path):
            return None
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                if height == 0:
                    return 0.0
                return width / height
        except Exception as e:
            return None

    def process(self, instance):
        
        images = instance.get(self.image_key)
        
        if images is None:
            images = []
        elif isinstance(images, str):
            images = [images]
        elif not isinstance(images, list):
            images = []
        if not images:
            return True
        ratios = []
        for img_path in images:
            ratio = self.compute_aspect_ratio(img_path)
            ratios.append(ratio)
        check_results = []
        for r in ratios:
            if r is None:
                check_results.append(False)
            else:
                check_results.append(self.min_ratio <= r <= self.max_ratio)

        if self.any_or_all == 'any':
            return any(check_results)
        else: 
            return all(check_results)
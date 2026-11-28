import os
from utils.op_util import Filter

class Image_Size_Filter(Filter):
        
    UNIT_MULTIPLIERS = {
        "bytes": 1,
        "kb": 1024,
        "mb": 1024 ** 2,
        "gb": 1024 ** 3,
        "tb": 1024 ** 4
    }

    def __init__(
        self,
        image_key="image_path",
        min_size=0,           
        max_size=float("inf"),
        size_unit="Bytes",    
        any_or_all="any",     
        operator_name="image_size_filter",
        accelerator="cpu",
        *args,
        **kwargs,
    ):
        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)
        
        self.image_key = image_key
        self.min_size = min_size
        self.max_size = max_size
        self.size_unit = size_unit.lower()
        self.any_or_all = any_or_all.lower()
        
        if self.size_unit not in self.UNIT_MULTIPLIERS:
             raise ValueError(f"Unsupported size unit: {size_unit}. Supported: {list(self.UNIT_MULTIPLIERS.keys())}")
        
        if self.any_or_all not in ["any", "all"]:
            raise ValueError(f"any_or_all parameter must be 'any' or 'all', got {any_or_all}")

    def get_file_size(self, path):
        if not path or not os.path.exists(path):
            return None
        try:
            size_in_bytes = os.path.getsize(path)
            multiplier = self.UNIT_MULTIPLIERS[self.size_unit]
            return size_in_bytes / multiplier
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

        check_results = []
        
        for img_path in images:
            size = self.get_file_size(img_path)
            if size is None:
                check_results.append(False)
            else:
                check_results.append(self.min_size <= size <= self.max_size)


        if self.any_or_all == 'any':
            return any(check_results)
        else:
            return all(check_results)
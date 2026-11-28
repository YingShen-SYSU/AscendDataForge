import os
from typing import Any, Dict, Optional
from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class ImageSizeFilterOperation(FilteringOperation):
    """图像文件大小过滤器

    根据图像文件的大小进行过滤。支持多种单位（bytes, kb, mb, gb, tb），
    可以设置最小和最大文件大小。支持单张或多张图像的过滤。
    """

    operation_type = OperationType.FILTERING

    UNIT_MULTIPLIERS = {
        "bytes": 1,
        "kb": 1024,
        "mb": 1024 ** 2,
        "gb": 1024 ** 3,
        "tb": 1024 ** 4
    }

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "根据图像文件大小过滤图像",
        "params": {
            "image_key": {
                "type": "string",
                "required": False,
                "default": "image",
                "description": "图像字段名"
            },
            "min_size": {
                "type": "number",
                "required": False,
                "default": 0,
                "description": "最小文件大小"
            },
            "max_size": {
                "type": "number",
                "required": False,
                "default": 1e308,
                "description": "最大文件大小"
            },
            "size_unit": {
                "type": "string",
                "required": False,
                "default": "bytes",
                "description": "大小单位：bytes, kb, mb, gb, tb"
            },
            "any_or_all": {
                "type": "string",
                "required": False,
                "default": "any",
                "description": "多图模式：'any' 任一满足 或 'all' 全部满足"
            }
        },
        "example": {
            "image_key": "image",
            "min_size": 1,
            "max_size": 10,
            "size_unit": "mb"
        }
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        size_unit_val = self.params.get('size_unit', 'bytes')
        if size_unit_val.lower() not in self.UNIT_MULTIPLIERS:
            raise ValueError("Unsupported size unit")
        any_or_all_val = self.params.get('any_or_all', 'any')
        if any_or_all_val.lower() not in ('any', 'all'):
            raise ValueError("any_or_all parameter must be 'any' or 'all'")

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        image_key = self.params.get('image_key', 'image')
        min_size = self.params.get('min_size', 0)
        max_size = self.params.get('max_size', float('inf'))
        size_unit = self.params.get('size_unit', 'bytes').lower()
        any_or_all = self.params.get('any_or_all', 'any').lower()

        multiplier = self.UNIT_MULTIPLIERS.get(size_unit, 1)

        def get_image_size(image_data):
            if image_data is None:
                return None
            try:
                # 判断是路径字符串还是已经加载的图像数据（ndarray）
                if isinstance(image_data, str):
                    # 路径字符串：从文件读取
                    if not os.path.exists(image_data):
                        return None
                    size_in_bytes = os.path.getsize(image_data)
                    return size_in_bytes / multiplier
                else:
                    # 已经是 ndarray：计算内存大小
                    import numpy as np
                    size_in_bytes = image_data.nbytes
                    return size_in_bytes / multiplier
            except Exception:
                return None

        def image_size_filter(row):
            images = row.get(image_key)

            if images is None:
                images = []
            elif isinstance(images, str):
                images = [images]
            elif not isinstance(images, list):
                # ndarray (single image, not in a list)
                images = [images]

            if not images:
                return True

            check_results = []

            for img_data in images:
                size = get_image_size(img_data)
                if size is None:
                    check_results.append(False)
                else:
                    check_results.append(min_size <= size <= max_size)

            if any_or_all == 'any':
                return any(check_results)
            else:
                return all(check_results)

        return dataset.filter(image_size_filter)

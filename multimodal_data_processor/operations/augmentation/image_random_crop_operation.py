import os
import random
from typing import Any, Dict, Optional

from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_cv2_backend


class ImageRandomCropOperation(AugmentationOperation):
    """图像随机裁剪

    从图像中随机裁剪多个子图像。可以指定裁剪数量、缩放比例范围和
    宽高比范围。适用于数据增强和训练样本扩充。

    注意：此操作需要安装opencv-python库。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "从图像中随机裁剪多个子图像",
        "params": {
            "image_key": {
                "type": "string",
                "required": False,
                "default": "image_path",
                "description": "输入图像字段名"
            },
            "min_scale": {
                "type": "number",
                "required": False,
                "default": 0.3,
                "description": "最小缩放比例"
            },
            "max_scale": {
                "type": "number",
                "required": False,
                "default": 0.6,
                "description": "最大缩放比例"
            },
            "aspect_ratio_range": {
                "type": "array",
                "required": False,
                "default": [0.75, 1.33],
                "description": "裁剪宽高比范围 [min, max]"
            },
            "num_crops": {
                "type": "integer",
                "required": False,
                "default": 3,
                "description": "每张图像裁剪的数量"
            },
            "output_key": {
                "type": "string",
                "required": False,
                "default": "crop_image_data_list",
                "description": "输出裁剪图像数据列表的字段名"
            }
        },
        "example": {
            "image_key": "image_path",
            "min_scale": 0.3,
            "max_scale": 0.6,
            "num_crops": 3
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        image_key = self.params.get('image_key', 'image_path')
        min_scale = self.params.get('min_scale', 0.3)
        max_scale = self.params.get('max_scale', 0.6)
        aspect_ratio_range = self.params.get('aspect_ratio_range', [0.75, 1.33])
        num_crops = self.params.get('num_crops', 3)
        output_key = self.params.get('output_key', 'crop_image_data_list')

        # 使用公共CV2后端
        cv2_backend = get_cv2_backend()

        def random_crop(row):
            image_data = row.get(image_key)
            if image_data is None:
                row[output_key] = []
                return row

            try:
                # 判断是路径字符串还是已经加载的图像数据（ndarray）
                if isinstance(image_data, str):
                    # 路径字符串：从文件读取
                    image = cv2_backend.imread(image_data)
                else:
                    # 已经是 ndarray：直接使用
                    image = image_data
                
                if image is None or (isinstance(image, list) and len(image) == 0):
                    row[output_key] = []
                    return row

                if len(image.shape) == 2:
                    import numpy as np
                    image = np.expand_dims(image, axis=-1)

                img_height, img_width = image.shape[:2]
                crop_data_list = []

                for _ in range(num_crops):
                    scale_h = random.uniform(min_scale, max_scale)
                    scale_w = random.uniform(min_scale, max_scale)
                    aspect_ratio = scale_w / scale_h

                    min_ratio = aspect_ratio_range[0]
                    max_ratio = aspect_ratio_range[1]
                    if aspect_ratio < min_ratio:
                        scale_w = scale_h * min_ratio
                    elif aspect_ratio > max_ratio:
                        scale_w = scale_h * max_ratio

                    crop_height = int(img_height * scale_h)
                    crop_width = int(img_width * scale_w)

                    y = random.randint(0, img_height - crop_height) if img_height > crop_height else 0
                    x = random.randint(0, img_width - crop_width) if img_width > crop_width else 0

                    crop = image[y:y + crop_height, x:x + crop_width]
                    crop_data_list.append(crop)

                # 如果只有一个裁剪结果，直接返回单个图像而非列表（保持 Tensor 格式可序列化）
                if num_crops == 1:
                    row[output_key] = crop_data_list[0]
                else:
                    row[output_key] = crop_data_list

            except Exception:
                row[output_key] = []

            return row

        return dataset.map(random_crop)

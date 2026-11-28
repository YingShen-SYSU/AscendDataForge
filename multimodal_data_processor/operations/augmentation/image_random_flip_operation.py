import os
import random
from typing import Any, Dict, Optional

from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_cv2_backend


class ImageRandomFlipOperation(AugmentationOperation):
    """图像随机翻转

    对图像应用随机翻转和旋转变换。包括水平翻转、垂直翻转和随机旋转。
    可以生成多个增强样本，适用于数据增强。

    注意：此操作需要安装opencv-python库。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "对图像应用随机翻转和旋转变换",
        "params": {
            "image_key": {
                "type": "string",
                "required": False,
                "default": "image_path",
                "description": "输入图像字段名"
            },
            "flip_horizontal_prob": {
                "type": "number",
                "required": False,
                "default": 0.3,
                "description": "水平翻转概率"
            },
            "flip_vertical_prob": {
                "type": "number",
                "required": False,
                "default": 0.3,
                "description": "垂直翻转概率"
            },
            "rotation_prob": {
                "type": "number",
                "required": False,
                "default": 0.3,
                "description": "旋转概率"
            },
            "num_augmentations": {
                "type": "integer",
                "required": False,
                "default": 3,
                "description": "每张图像生成的增强样本数量"
            },
            "output_key": {
                "type": "string",
                "required": False,
                "default": "flip_image_data_list",
                "description": "输出增强图像数据列表的字段名"
            }
        },
        "example": {
            "image_key": "image_path",
            "flip_horizontal_prob": 0.3,
            "flip_vertical_prob": 0.3,
            "num_augmentations": 3
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        image_key = self.params.get('image_key', 'image_path')
        flip_horizontal_prob = self.params.get('flip_horizontal_prob', 0.3)
        flip_vertical_prob = self.params.get('flip_vertical_prob', 0.3)
        rotation_prob = self.params.get('rotation_prob', 0.3)
        num_augmentations = self.params.get('num_augmentations', 3)
        output_key = self.params.get('output_key', 'flip_image_data_list')

        # 使用公共CV2后端
        cv2_backend = get_cv2_backend()

        def random_flip(row):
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
                    if len(image.shape) == 2:
                        image = cv2_backend.cvtColor(image, cv2_backend.COLOR_GRAY2BGR)
                
                if image is None or (isinstance(image, list) and len(image) == 0):
                    row[output_key] = []
                    return row

                augment_data_list = []

                for _ in range(num_augmentations):
                    augmented_image = image.copy()

                    if random.random() < flip_horizontal_prob:
                        augmented_image = cv2_backend.flip(augmented_image, 1)

                    if random.random() < flip_vertical_prob:
                        augmented_image = cv2_backend.flip(augmented_image, 0)

                    if random.random() < rotation_prob:
                        h, w = image.shape[:2]
                        import cv2
                        center = (w // 2, h // 2)
                        M = cv2.getRotationMatrix2D(center, random.randint(1, 359), 1.0)
                        augmented_image = cv2.warpAffine(augmented_image, M, (w, h))

                    augment_data_list.append(augmented_image)

                # 如果只有一个增强结果，直接返回单个图像而非列表（保持 Tensor 格式可序列化）
                if num_augmentations == 1:
                    row[output_key] = augment_data_list[0]
                else:
                    row[output_key] = augment_data_list

            except Exception:
                row[output_key] = []

            return row

        return dataset.map(random_flip)

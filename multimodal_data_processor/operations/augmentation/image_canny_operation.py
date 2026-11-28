from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_cv2_backend
import numpy as np

# 注意：不再在文件顶部 import cv2，全部走 get_cv2_backend() 懒加载


class ImageCannyAugmentationOperation(AugmentationOperation):
    """Canny边缘检测增强

    对图像应用Canny边缘检测算法，生成边缘图。可用于图像预处理、
    特征提取或数据增强。

    注意：此操作需要安装opencv-python库。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "应用Canny边缘检测生成边缘图",
        "params": {
            "image_key": {
                "type": "string",
                "required": False,
                "default": "image_path",
                "description": "输入图像字段名"
            },
            "low_threshold": {
                "type": "integer",
                "required": False,
                "default": 30,
                "description": "Canny低阈值"
            },
            "high_threshold": {
                "type": "integer",
                "required": False,
                "default": 100,
                "description": "Canny高阈值"
            },
            "output_key": {
                "type": "string",
                "required": False,
                "default": "canny_image_data",
                "description": "输出边缘图数据的字段名"
            }
        },
        "example": {
            "image_key": "image_path",
            "low_threshold": 30,
            "high_threshold": 100
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        image_key = self.params.get('image_key', 'image_path')
        low_threshold = self.params.get('low_threshold', 30)
        high_threshold = self.params.get('high_threshold', 100)
        output_key = self.params.get('output_key', 'canny_image_data')

        cv2_backend = get_cv2_backend()

        def apply_canny(row):
            image_data = row.get(image_key)
            
            if image_data is None:
                row[output_key] = None
                return row

            try:
                # 判断是路径字符串还是已经加载的图像数据（ndarray）
                if isinstance(image_data, str):
                    # 路径字符串：从文件读取灰度图
                    image = cv2_backend.imread(image_data, cv2_backend.IMREAD_GRAYSCALE)
                else:
                    # 已经是 ndarray：直接使用
                    image = image_data
                    # 如果是彩色图像，转换为灰度图
                    # Ray Data 读取的图像是 RGB 格式
                    if len(image.shape) == 3 and image.shape[2] == 3:
                        # 使用标准灰度转换公式: 0.299*R + 0.587*G + 0.114*B
                        image = np.dot(image[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)
                
                if image is None or (isinstance(image, list) and len(image) == 0):
                    row[output_key] = None
                    return row

                # Canny边缘检测
                canny_edges = cv2_backend.Canny(image, low_threshold, high_threshold)
                row[output_key] = canny_edges

            except Exception as e:
                row[output_key] = None

            return row

        return dataset.map(apply_canny)

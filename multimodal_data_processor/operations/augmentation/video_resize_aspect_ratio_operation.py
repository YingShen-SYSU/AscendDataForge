import os
import shutil
from typing import Any, Dict

from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.lazy_imports import get_cv2_backend


class VideoResizeAspectRatioOperation(AugmentationOperation):
    """视频宽高比调整

    调整视频的宽高比，通过添加黑边（letterboxing）来保持视频内容完整。
    支持设置目标宽高比范围，如果视频已在范围内则不进行调整。

    注意：此操作需要安装opencv-python库。
    注意：由于OpenCV与Ray分布式可能存在兼容性问题，建议在本地环境测试。
    """

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "通过添加黑边调整视频宽高比",
        "params": {
            "video_key": {
                "type": "string",
                "required": False,
                "default": "video_path",
                "description": "输入视频路径字段名"
            },
            "output_key": {
                "type": "string",
                "required": False,
                "default": "output_video_path",
                "description": "输出视频路径字段名"
            },
            "output_folder": {
                "type": "string",
                "required": False,
                "default": "./output/videos/",
                "description": "输出视频保存目录"
            },
            "target_aspect_ratio_range": {
                "type": "array",
                "required": False,
                "default": [1.7, 1.9],
                "description": "目标宽高比范围 [min, max]（宽/高）"
            }
        },
        "example": {
            "video_key": "video_path",
            "output_folder": "./output/videos/",
            "target_aspect_ratio_range": [1.7, 1.9]
        }
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        video_key = self.params.get('video_key', 'video_path')
        output_key = self.params.get('output_key', 'output_video_path')
        output_folder = self.params.get('output_folder', './output/videos/')
        target_aspect_ratio_range = self.params.get('target_aspect_ratio_range', [1.7, 1.9])

        # 使用公共CV2后端
        cv2_backend = get_cv2_backend()

        def resize_video(row):
            input_path = row.get(video_key)
            if not input_path or not os.path.exists(input_path):
                row[output_key] = None
                return row

            try:
                output_video_path = os.path.join(output_folder, "output_" + os.path.basename(input_path))

                # 使用公共后端打开视频
                cap = cv2_backend.VideoCapture(input_path)
                if not cap or not cap.isOpened():
                    row[output_key] = None
                    return row

                os.makedirs(output_folder, exist_ok=True)

                fps = int(cap.get(cv2_backend.CAP_PROP_FPS)) if cap.get(cv2_backend.CAP_PROP_FPS) else 30
                width = int(cap.get(cv2_backend.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2_backend.CAP_PROP_FRAME_HEIGHT))

                original_aspect_ratio = width / height if height != 0 else 0

                target_aspect_ratio = (target_aspect_ratio_range[0] + target_aspect_ratio_range[1]) / 2

                # 当前宽高比在目标范围内，无需调整
                if target_aspect_ratio_range[0] <= original_aspect_ratio <= target_aspect_ratio_range[1]:
                    shutil.copy(input_path, output_video_path)
                    cap.release()
                    row[output_key] = output_video_path
                    return row

                if original_aspect_ratio > target_aspect_ratio:
                    # 太宽，上下加黑边
                    new_height = int(width / target_aspect_ratio)
                    padding_top = (new_height - height) // 2
                    padding_bottom = new_height - height - padding_top
                    padding_left = 0
                    padding_right = 0
                    out_width = width
                    out_height = new_height
                else:
                    # 太高，左右加黑边
                    new_width = int(height * target_aspect_ratio)
                    padding_left = (new_width - width) // 2
                    padding_right = new_width - width - padding_left
                    padding_top = 0
                    padding_bottom = 0
                    out_width = new_width
                    out_height = height

                fourcc = cv2_backend.VideoWriter_fourcc(*'mp4v')
                out = cv2_backend.VideoWriter(output_video_path, fourcc, fps, (out_width, out_height))

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if padding_top > 0 or padding_bottom > 0 or padding_left > 0 or padding_right > 0:
                        padded_frame = cv2_backend.copyMakeBorder(
                            frame,
                            padding_top, padding_bottom,
                            padding_left, padding_right,
                            cv2_backend.BORDER_CONSTANT,
                            value=[0, 0, 0]
                        )
                    else:
                        padded_frame = frame

                    if (out_width, out_height) != (padded_frame.shape[1], padded_frame.shape[0]):
                        padded_frame = cv2_backend.resize(padded_frame, (out_width, out_height))

                    out.write(padded_frame)

                cap.release()
                out.release()

                row[output_key] = output_video_path

            except Exception:
                row[output_key] = None

            return row

        return dataset.map(resize_video)

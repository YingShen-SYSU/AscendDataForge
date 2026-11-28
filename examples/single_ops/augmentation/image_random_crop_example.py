#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ImageRandomCropOperation 示例脚本

功能描述:
    图像随机裁剪增强

运行方式:
    python examples/single_ops/augmentation/image_random_crop_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import ImageLoadingOperation
from multimodal_data_processor.operations.augmentation import ImageRandomCropOperation
from multimodal_data_processor.operations.saving import ImageSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig
from multimodal_data_processor.core.operation import Operation
from multimodal_data_processor.tracking.tracking import OperationType
os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_image_results


init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "random_crop")


def example_image_random_crop():
    """图像随机裁剪示例"""
    print("=" * 60)
    print("示例：图像随机裁剪")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    pipeline.add_operation(ImageLoadingOperation({
        "data_paths": [DATA_DIR],
        "modalities": ["image"]
    }))
    
    pipeline.add_operation(ImageRandomCropOperation({
        "image_key": "image",
        "crop_height": 224,
        "crop_width": 224,
        "num_crops": 3,
        "output_key": "crop_image_data_list"
    }))
    
    output_path = os.path.join(OUTPUT_DIR, "random_crop_output.parquet")
    pipeline.add_operation(ImageSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    total_count = result.dataset.count()
    print(f"共处理 {total_count} 条数据")

    print(f"\n最终统计结果:")
    print(f"  总处理记录数: {total_count}")
    
    print("\n裁剪图像信息:")
    display_image_results(output_path, image_field_name='crop_image_data_list')
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        example_image_random_crop()
    finally:
        shutdown_ray()

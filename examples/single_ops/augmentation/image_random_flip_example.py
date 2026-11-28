#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ImageRandomFlipOperation 示例脚本

功能描述:
    图像随机翻转增强，支持水平翻转、垂直翻转和旋转

运行方式:
    python examples/single_ops/augmentation/image_random_flip_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import ImageLoadingOperation
from multimodal_data_processor.operations.augmentation import ImageRandomFlipOperation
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
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "random_flip")


def example_image_random_flip():
    """图像随机翻转示例"""
    print("=" * 60)
    print("示例：图像随机翻转")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    pipeline.add_operation(ImageLoadingOperation({
        "data_paths": [DATA_DIR]
    }))
    
    pipeline.add_operation(ImageRandomFlipOperation({
        "image_key": "image",
        "flip_horizontal_prob": 0.3,
        "flip_vertical_prob": 0.3,
        "rotation_prob": 0.3,
        "num_augmentations": 3,
        "output_key": "flip_image_data_list"
    }))
    
    output_path = os.path.join(OUTPUT_DIR, "random_flip_output.parquet")
    pipeline.add_operation(ImageSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    print(f"增强完成，共 {result.dataset.count()} 条数据")
    
    print("\n处理后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        flip_list = item.get('flip_image_data_list', [])
        print(f"  记录 {i+1}: 生成了 {len(flip_list)} 个翻转图像")
        if i >= 2:
            break
    
    print("\n翻转图像信息:")
    display_image_results(output_path, image_field_name='flip_image_data_list')
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        example_image_random_flip()
    finally:
        shutdown_ray()

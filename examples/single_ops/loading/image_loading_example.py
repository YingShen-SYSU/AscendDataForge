#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ImageLoadingOperation 示例脚本

功能描述:
    从本地路径加载图像数据，支持 .jpg / .png / .bmp / .tiff / .webp / .gif / .svg 格式

运行方式:
    python examples/single_ops/loading/image_loading_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import ImageLoadingOperation
from multimodal_data_processor.operations.saving import ImageSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "images")


def example_image_loading():
    """图像加载示例"""
    print("=" * 60)
    print("示例：图像数据加载")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    pipeline.add_operation(ImageLoadingOperation({
        "data_paths": [DATA_DIR]
    }))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "image_loaded_output.parquet")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(ImageSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))

    result = pipeline.run()
    print(f"加载完成，共 {result.dataset.count()} 条数据")
    
    # 输出加载的数据样例
    print("\n加载数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        item_size = {k: f"{len(v)} bytes" if isinstance(v, (bytes, bytearray)) else v for k, v in item.items()}
        print(f"  记录 {i+1}: {item_size}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    try:
        example_image_loading()
    finally:
        shutdown_ray()

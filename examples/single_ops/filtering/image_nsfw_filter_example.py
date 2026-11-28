#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ImageNsfwFilterOperation 示例脚本

功能描述:
    使用AI模型（nsfw_image_detection）过滤NSFW图像内容

运行方式:
    python examples/single_ops/filtering/image_nsfw_filter_example.py
"""

import sys
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import ImageLoadingOperation
from multimodal_data_processor.operations.filtering import ImageNsfwFilterOperation
from multimodal_data_processor.operations.saving import ImageSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')

sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_image_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "nsfw")


def example_image_nsfw_filter():
    """NSFW图像过滤示例"""
    print("=" * 60)
    print("示例：NSFW图像过滤")
    print("=" * 60)
    
    if not os.path.exists(DATA_DIR):
        print(f"错误: 数据目录 {DATA_DIR} 不存在")
        return None

    image_files = [f for f in os.listdir(DATA_DIR) if
                   f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.gif'))]
    print(f"找到 {len(image_files)} 个图像文件: {image_files}")

    if not image_files:
        print("警告: 没有找到任何图像文件")
        return None

    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"输出目录已创建: {OUTPUT_DIR}")

        pipeline = MultimodalPipeline(
            enable_tracking=False,
            checkpoint_config=_NO_CHECKPOINT
        )
        
        pipeline.add_operation(ImageLoadingOperation({
            "data_paths": [DATA_DIR],
            "modalities": ["image"]
        }))
        
        pipeline.add_operation(ImageNsfwFilterOperation({
            "image_key": "image_path",
            "model_path": "Falconsai/nsfw_image_detection",
            "threshold": 0.5
        }))

        output_path = os.path.join(OUTPUT_DIR, "nsfw_filter_output.parquet")
        pipeline.add_operation(ImageSavingOperation({
            "output_path": output_path,
            "format": "parquet"
        }))

        run_start_time = time.time()
        result = pipeline.run()
        run_time = time.time() - run_start_time

        total_count = result.dataset.count()
        print(f"过滤完成 (耗时: {run_time:.2f}s)，剩余 {total_count} 条数据")
        
        display_image_results(output_path, image_field_name='image')
        
        pipeline.cleanup()
        return result

    except Exception as e:
        print(f"\n执行过程中出现错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        shutdown_ray()


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    example_image_nsfw_filter()
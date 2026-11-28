#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ImageCannyAugmentationOperation 示例脚本

功能描述:
    Canny边缘检测，提取图像边缘

运行方式:
    python examples/single_ops/augmentation/image_canny_example.py
"""

import sys
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import ImageLoadingOperation
from multimodal_data_processor.operations.augmentation import ImageCannyAugmentationOperation
from multimodal_data_processor.operations.saving import ImageSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')

# 导入公共函数
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_image_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "canny")


def example_image_canny():
    """Canny边缘检测并保存结果示例"""
    print("=" * 60)
    print("示例：Canny边缘检测")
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

        print("\n创建管道...")
        pipeline = MultimodalPipeline(
            enable_tracking=False,
            checkpoint_config=_NO_CHECKPOINT
        )
        print("管道创建成功")

        print("\n添加图像加载操作...")
        loading_config = {
            "data_paths": [DATA_DIR],
            "modalities": ["image"]
        }
        print(f"加载配置: {loading_config}")

        pipeline.add_operation(ImageLoadingOperation(loading_config))
        print("图像加载操作添加成功")

        print("\n添加Canny边缘检测操作...")
        canny_config = {
            "low_threshold": 50,
            "high_threshold": 150
        }
        pipeline.add_operation(ImageCannyAugmentationOperation(canny_config))
        print("Canny边缘检测操作添加成功")

        output_path = os.path.join(OUTPUT_DIR, "canny_output.parquet")
        pipeline.add_operation(ImageSavingOperation({
            "output_path": output_path,
            "format": "parquet"
        }))

        print("\n运行管道...")
        run_start_time = time.time()
        result = pipeline.run()
        run_time = time.time() - run_start_time

        total_count = result.dataset.count()
        print(f"管道运行完成 (耗时: {run_time:.2f}s)")
        print(f"共处理 {total_count} 条数据")

        print(f"\n最终统计结果:")
        print(f"  总处理记录数: {total_count}")

        # 使用公共函数显示图像结果
        display_image_results(output_path, image_field_name='canny_image_data')

        pipeline.cleanup()
        return total_count

    except Exception as e:
        print(f"\n执行过程中出现错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        shutdown_ray()


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    example_image_canny()

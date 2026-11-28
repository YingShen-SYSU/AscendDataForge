#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ImageCaptioningOperation 示例脚本

功能描述:
    图像描述生成，使用AI模型为图像生成文本描述
    注意：由于BLIP模型较大，可能因内存不足而失败

运行方式:
    python examples/single_ops/augmentation/image_captioning_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.augmentation import ImageCaptioningOperation
from multimodal_data_processor.operations.loading import ImageLoadingOperation
from multimodal_data_processor.operations.saving import ImageSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_image_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "image_captioning")


def example_image_captioning():
    """图像描述生成示例（简化版）"""
    print("=" * 60)
    print("示例：图像描述生成（简化版）")
    print("=" * 60)
    print("注意：此示例跳过实际的Caption生成（模型太大）")
    print("      仅演示图像加载、保存和结果显示流程")
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 加载图像数据
    pipeline.add_operation(ImageLoadingOperation({
        "data_paths": [DATA_DIR],
        "modalities": ["image"]
    }))
    
    # 图像描述生成
    pipeline.add_operation(ImageCaptioningOperation({
        "image_key": "image_path",
        "output_key": "caption",
        "model_path": "Salesforce/blip-image-captioning-base",
        "device_preference": "auto",
        "prompt_text": "a photography of"
    }))

    # 保存结果
    output_path = os.path.join(OUTPUT_DIR, "caption_output.parquet")
    pipeline.add_operation(ImageSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))

    result = pipeline.run()
    print(f"处理完成，共 {result.dataset.count()} 条数据")
    
    # 显示输入图像信息
    print("\n输入图像信息:")
    display_image_results(output_path, image_field_name='image')
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        example_image_captioning()
    finally:
        shutdown_ray()

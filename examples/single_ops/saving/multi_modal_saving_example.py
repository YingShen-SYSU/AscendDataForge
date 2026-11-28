#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MultiModalSavingOperation 示例脚本

功能描述:
    将多模态数据集保存到指定路径，支持 json / parquet / csv 格式

运行方式:
    python examples/single_ops/saving/multi_modal_saving_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.saving import MultiModalSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_image_results, display_audio_results, display_video_results, display_text_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "multimodal_sample.json")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "multimodal_saving")


def example_multi_modal_saving():
    """多模态保存示例"""
    print("=" * 60)
    print("示例：多模态数据保存")
    print("=" * 60)
    
    if not os.path.exists(DATA_FILE):
        print(f"错误: 数据文件 {DATA_FILE} 不存在")
        return None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"输出目录已创建: {OUTPUT_DIR}")
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 步骤1: 加载多模态数据
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE]
    }))
    
    # 步骤2: 保存数据
    output_path = os.path.join(OUTPUT_DIR, "multimodal_output.parquet")
    pipeline.add_operation(MultiModalSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    print(f"保存完成，共 {result.dataset.count()} 条数据")
    
    # 显示保存的多模态结果
    print("\n" + "=" * 60)
    print("多模态数据保存结果")
    print("=" * 60)
    
    # 尝试显示图像结果
    try:
        display_image_results(output_path, image_field_name='image', max_files=2, save_images=False)
    except Exception as e:
        print(f"  (无法显示图像: {e})")
    
    # 尝试显示音频结果
    try:
        display_audio_results(output_path, audio_field_name='audio', max_files=2, save_audio=False)
    except Exception as e:
        print(f"  (无法显示音频: {e})")
    
    # 尝试显示视频结果
    try:
        display_video_results(output_path, video_field_name='video', max_files=2, save_videos=False)
    except Exception as e:
        print(f"  (无法显示视频: {e})")
    
    # 尝试显示文本结果
    try:
        display_text_results(output_path, text_field_name='text', max_files=2)
    except Exception as e:
        print(f"  (无法显示文本: {e})")
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    example_multi_modal_saving()

shutdown_ray()

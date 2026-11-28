#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AudioSavingOperation 示例脚本

功能描述:
    将音频数据集保存到指定路径

运行方式:
    python examples/single_ops/saving/audio_saving_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import AudioLoadingOperation
from multimodal_data_processor.operations.saving import AudioSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_audio_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "audios")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "audio_saving")


def example_audio_saving():
    """音频保存示例"""
    print("=" * 60)
    print("示例：音频数据保存")
    print("=" * 60)
    
    if not os.path.exists(DATA_DIR):
        print(f"错误: 数据目录 {DATA_DIR} 不存在")
        return None

    audio_files = [f for f in os.listdir(DATA_DIR) if
                  f.lower().endswith(('.mp3', '.wav', '.aac', '.flac', '.ogg', '.m4a'))]
    print(f"找到 {len(audio_files)} 个音频文件: {audio_files}")

    if not audio_files:
        print("警告: 没有找到任何音频文件")
        return None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"输出目录已创建: {OUTPUT_DIR}")
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 步骤1: 加载音频数据
    pipeline.add_operation(AudioLoadingOperation({
        "data_paths": [DATA_DIR]
    }))
    
    # 步骤2: 保存数据
    output_path = os.path.join(OUTPUT_DIR, "audio_output.parquet")
    pipeline.add_operation(AudioSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    print(f"保存完成，共 {result.dataset.count()} 条数据")
    
    # 显示保存的音频结果
    display_audio_results(output_path, audio_field_name='path')
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    example_audio_saving()

shutdown_ray()

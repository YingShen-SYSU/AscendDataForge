#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VideoSavingOperation 示例脚本

功能描述:
    将视频数据集保存到指定路径

运行方式:
    python examples/single_ops/saving/video_saving_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import VideoLoadingOperation
from multimodal_data_processor.operations.saving import VideoSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_video_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "videos")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "video_saving")


def example_video_saving():
    """视频保存示例"""
    print("=" * 60)
    print("示例：视频数据保存")
    print("=" * 60)
    
    if not os.path.exists(DATA_DIR):
        print(f"错误: 数据目录 {DATA_DIR} 不存在")
        return None

    video_files = [f for f in os.listdir(DATA_DIR) if
                   f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm'))]
    print(f"找到 {len(video_files)} 个视频文件: {video_files}")

    if not video_files:
        print("警告: 没有找到任何视频文件")
        return None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"输出目录已创建: {OUTPUT_DIR}")
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 步骤1: 加载视频数据
    pipeline.add_operation(VideoLoadingOperation({
        "data_paths": [DATA_DIR]
    }))
    
    # 步骤2: 保存数据
    output_path = os.path.join(OUTPUT_DIR, "video_output.parquet")
    pipeline.add_operation(VideoSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    print(f"保存完成，共 {result.dataset.count()} 条数据")
    
    # 显示保存的视频结果
    display_video_results(output_path, video_field_name='path')
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    example_video_saving()

shutdown_ray()

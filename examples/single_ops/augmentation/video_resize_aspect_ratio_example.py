#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VideoResizeAspectRatioOperation 示例脚本

功能描述:
    调整视频宽高比，将视频缩放到目标宽高比范围

运行方式:
    python examples/single_ops/augmentation/video_resize_aspect_ratio_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation
from multimodal_data_processor.operations.saving import VideoSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_video_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "videos", "Megamind.avi")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "videos_resize")


def example_video_resize_aspect_ratio():
    """视频宽高比调整示例"""
    print("=" * 60)
    print("示例：视频宽高比调整")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 加载数据
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE],
        "modalities": ["video"]
    }))
    
    # 视频宽高比调整
    pipeline.add_operation(VideoResizeAspectRatioOperation({
        "video_key": "video_path",
        "output_key": "resized_video_path",
        "output_folder": OUTPUT_DIR,
        "target_aspect_ratio_range": [0.5, 2.0]
    }))
    
    # 保存结果
    output_path = os.path.join(OUTPUT_DIR, "video_resize_output.parquet")
    pipeline.add_operation(VideoSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    print(f"调整完成，共 {result.dataset.count()} 条数据")
    
    print("\n处理后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: resized_video_path={item.get('resized_video_path', 'N/A')}")
        if i >= 2:
            break
    
    # 显示视频结果信息
    print("\n显示处理后视频信息:")
    display_video_results(
        output_path=OUTPUT_DIR,
        video_field_name='resized_video_path',
        max_files=3,
        save_videos=True,
        videos_output_dir=os.path.join(OUTPUT_DIR, 'exported_videos'),
        video_format='mp4'
    )
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        example_video_resize_aspect_ratio()
    finally:
        shutdown_ray()

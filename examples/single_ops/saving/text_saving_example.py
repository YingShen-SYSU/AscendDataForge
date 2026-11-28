#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TextSavingOperation 示例脚本

功能描述:
    将文本数据集保存到指定路径，支持 json / jsonl / csv / parquet 格式

运行方式:
    python examples/single_ops/saving/text_saving_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray, display_text_results

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "multimodal_sample.json")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "output", "text_saving")


def example_text_saving():
    """文本保存示例"""
    print("=" * 60)
    print("示例：文本数据保存")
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
    
    # 步骤1: 加载文本数据
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE],
        "modalities": ["text"]
    }))
    
    # 步骤2: 保存数据
    output_path = os.path.join(OUTPUT_DIR, "text_output.parquet")
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))
    
    result = pipeline.run()
    print(f"保存完成，共 {result.dataset.count()} 条数据")
    
    # 显示保存的文本结果
    display_text_results(output_path, text_field_name='text')
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    example_text_saving()

shutdown_ray()

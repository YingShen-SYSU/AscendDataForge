#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TextLoadingOperation 示例脚本

功能描述:
    从文本文件加载数据，支持 .txt / .json / .jsonl / .csv 格式

运行方式:
    python examples/single_ops/loading/text_loading_example.py
"""

import sys
import os

# 获取项目根目录（脚本位于 examples/single_ops/loading/）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import TextLoadingOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "sample.json")


def example_text_loading():
    """文本加载示例"""
    print("=" * 60)
    print("示例：文本数据加载")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    pipeline.add_operation(TextLoadingOperation({
        "data_paths": [DATA_FILE]
    }))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "text_loaded_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))

    result = pipeline.run()
    print(f"加载完成，共 {result.dataset.count()} 条数据")
    
    # 输出加载的数据样例
    print("\n加载数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_text_loading()

shutdown_ray()

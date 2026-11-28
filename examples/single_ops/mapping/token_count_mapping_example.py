#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TokenCountMappingOperation 示例脚本

功能描述:
    Token计数映射，统计每条记录的token数量

运行方式:
    python examples/single_ops/mapping/token_count_mapping_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.mapping import TokenCountMappingOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "token_count_sample.json")


def example_token_count_mapping():
    """Token计数映射示例"""
    print("=" * 60)
    print("示例：Token计数映射")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 加载数据
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE],
        "modalities": ["text"]
    }))
    
    # Token计数映射
    pipeline.add_operation(TokenCountMappingOperation({
        "text_field": "content",
        "token_count_field": "token_count",
        "char_count_field": "char_count",
        "tokenizer": "whitespace",
        "print_stats": True
    }))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "token_count_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))

    result = pipeline.run()
    print(f"映射完成，共 {result.dataset.count()} 条数据")
    
    print("\n映射后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: token_count={item.get('token_count', 'N/A')}, char_count={item.get('char_count', 'N/A')}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_token_count_mapping()

shutdown_ray()

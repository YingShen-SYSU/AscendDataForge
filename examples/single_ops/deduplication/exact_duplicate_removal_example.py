#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ExactDuplicateRemovalOperation 示例脚本

功能描述:
    精确去重，移除完全相同的数据记录（调用 Ray Dataset.distinct()）

运行方式:
    python examples/single_ops/deduplication/exact_duplicate_removal_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.deduplication import ExactDuplicateRemovalOperation
from multimodal_data_processor.operations.saving import MultiModalSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "texts", "test_duplicate.txt")


def example_exact_duplicate_removal():
    """精确去重示例"""
    print("=" * 60)
    print("示例：精确去重")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 加载数据
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE],
        "modalities": ["text", "image"]
    }))
    
    # 精确去重
    pipeline.add_operation(ExactDuplicateRemovalOperation({}))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "dedup_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(MultiModalSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))

    result = pipeline.run()
    print(f"去重完成，共 {result.dataset.count()} 条数据")
    
    print("\n去重后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_exact_duplicate_removal()

shutdown_ray()

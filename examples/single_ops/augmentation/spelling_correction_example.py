#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SpellingCorrectionOperation 示例脚本

功能描述:
    拼写纠正，使用词典和编辑距离算法自动纠正文本中的拼写错误

运行方式:
    python examples/single_ops/augmentation/spelling_correction_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.augmentation import SpellingCorrectionOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "texts", "test_spelling.txt")


def example_spelling_correction():
    """拼写纠正示例"""
    print("=" * 60)
    print("示例：拼写纠正")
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
    
    # 拼写纠正
    pipeline.add_operation(SpellingCorrectionOperation({
        "text_key": "text",
        "max_dictionary_edit_distance": 2,
        "max_edit_distance": 2,
        "prefix_length": 7,
        "dictionary_path": None
    }))
    
    # 保存结果
    output_path = os.path.join(PROJECT_ROOT, "data", "output", "spelling_correction_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))
    
    result = pipeline.run()
    print(f"纠正完成，共 {result.dataset.count()} 条数据")
    
    print("\n处理后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_spelling_correction()

shutdown_ray()

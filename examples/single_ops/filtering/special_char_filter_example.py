#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SpecialCharFilterOperation 示例脚本

功能描述:
    过滤包含指定特殊字符的文本样本，常用于过滤包含HTML标签、路径分隔符等特殊字符的文本

运行方式:
    python examples/single_ops/filtering/special_char_filter_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.filtering import SpecialCharFilterOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "special_char_test_data.json")


def example_special_char_filter():
    """特殊字符过滤示例"""
    print("=" * 60)
    print("示例：特殊字符过滤")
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
    
    # 特殊字符过滤
    pipeline.add_operation(SpecialCharFilterOperation({
        "special_chars": ["<", ">", "`", "/"],
        "text_key": "text"
    }))

    # 保存结果
    output_path = os.path.join(PROJECT_ROOT, "data", "output", "special_char_filter_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))

    result = pipeline.run()
    print(f"过滤完成，剩余 {result.dataset.count()} 条数据")
    
    print("\n过滤后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_special_char_filter()

shutdown_ray()

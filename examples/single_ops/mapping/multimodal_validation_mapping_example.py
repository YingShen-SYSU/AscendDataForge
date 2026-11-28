#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MultimodalValidationMappingOperation 示例脚本

功能描述:
    多模态验证映射，验证图像-文本对的质量和匹配度

运行方式:
    python examples/single_ops/mapping/multimodal_validation_mapping_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.mapping import MultimodalValidationMappingOperation
from multimodal_data_processor.operations.saving import MultiModalSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "multimodal_validation_test.json")


def example_multimodal_validation_mapping():
    """多模态验证映射示例"""
    print("=" * 60)
    print("示例：多模态验证映射")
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
    
    # 多模态验证映射
    pipeline.add_operation(MultimodalValidationMappingOperation({
        "image_key": "image_path",
        "text_key": "text",
        "validation_rules": {
            "min_text_length": 10,
            "max_text_length": 1000,
            "require_image": True
        }
    }))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "multimodal_validation_output.parquet")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(MultiModalSavingOperation({
        "output_path": output_path,
        "format": "parquet"
    }))

    result = pipeline.run()
    print(f"验证完成，共 {result.dataset.count()} 条数据")
    
    print("\n验证后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_multimodal_validation_mapping()

shutdown_ray()

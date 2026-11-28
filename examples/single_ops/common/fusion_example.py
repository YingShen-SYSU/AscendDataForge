#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FusionOperation 示例脚本

功能描述:
    融合操作：将多个 Operation 实例合并为一个原子操作以减少中间传输开销
    注意：需通过 Python API 传入 Operation 实例列表，不支持纯字符串配置

运行方式:
    python examples/single_ops/common/fusion_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.filtering import QualityBasedFilterOperation
from multimodal_data_processor.operations.augmentation import TextNormalizationOperation
from multimodal_data_processor.operations.common import FusionOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "test_fusion.json")


def example_fusion():
    """融合操作示例"""
    print("=" * 60)
    print("示例：融合操作")
    print("=" * 60)
    
    # 创建要融合的操作列表
    operations = [
        QualityBasedFilterOperation({
            "quality_threshold": 0.5
        }),
        TextNormalizationOperation({
            "text_key": "text"
        })
    ]
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 加载数据
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE],
        "modalities": ["text"]
    }))
    
    # 融合操作
    pipeline.add_operation(FusionOperation(operations, {}))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "fusion_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))

    result = pipeline.run()
    print(f"融合处理完成，共 {result.dataset.count()} 条数据")
    
    print("\n融合处理后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_fusion()

shutdown_ray()

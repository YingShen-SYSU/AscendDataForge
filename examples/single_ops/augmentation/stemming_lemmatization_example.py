#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
StemmingLemmatizationOperation 示例脚本

功能描述:
    词干提取和词形还原，支持多种模式

运行方式:
    python examples/single_ops/augmentation/stemming_lemmatization_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.augmentation import StemmingLemmatizationOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "texts", "test_stemming.txt")


def example_stemming_lemmatization():
    """词干提取和词形还原示例"""
    print("=" * 60)
    print("示例：词干提取和词形还原")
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
    
    # 词干提取和词形还原
    pipeline.add_operation(StemmingLemmatizationOperation({
        "text_key": "text",
        "mode": "stem"  # 可选: stem, lemma
    }))
    
    # 保存结果
    output_path = os.path.join(PROJECT_ROOT, "data", "output", "stemming_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(TextSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))
    
    result = pipeline.run()
    print(f"处理完成，共 {result.dataset.count()} 条数据")
    
    print("\n处理后数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    return result


if __name__ == "__main__":
    example_stemming_lemmatization()

shutdown_ray()

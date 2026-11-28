#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CiderSampleFilterOperation 示例脚本

功能描述:
    基于CIDEr分数过滤低相似度文本，专为图像描述任务设计

运行方式:
    python examples/single_ops/filtering/cider_sample_filter_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.filtering import CiderSampleFilterOperation
from multimodal_data_processor.operations.saving import TextSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "cider_test_data.json")


def example_cider_filter():
    """CIDEr分数过滤示例"""
    print("=" * 60)
    print("示例：CIDEr分数过滤")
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
    
    # CIDEr过滤
    pipeline.add_operation(CiderSampleFilterOperation({
        "threshold": 0.5,
        "n": 4,
        "sigma": 6.0,
        "df_mode": "coco-val-df",
        "idf_path": None,
        "reference_key": "reference_text",
        "text_key": "input_text"
    }))

    # 保存结果
    output_path = os.path.join(PROJECT_ROOT, "data", "output", "cider_filter_output.json")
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
    example_cider_filter()

shutdown_ray()

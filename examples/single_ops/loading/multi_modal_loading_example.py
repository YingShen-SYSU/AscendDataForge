#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MultiModalLoadingOperation 示例脚本

功能描述:
    加载多模态数据，自动检测文件类型或按指定模态过滤
    支持 text / image / audio / video 多种模态

运行方式:
    python examples/single_ops/loading/multi_modal_loading_example.py
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, PROJECT_ROOT)

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.saving import MultiModalSavingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig

os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'examples'))
from common import init_ray, shutdown_ray

init_ray()

_NO_CHECKPOINT = CheckpointConfig(enabled=False)
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "sample.json")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def example_multi_modal_loading():
    """多模态加载示例"""
    print("=" * 60)
    print("示例：多模态数据加载")
    print("=" * 60)
    
    pipeline = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    # 方式1: 自动检测模态
    print("\n方式1: 自动检测模态")
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE]
    }))

    output_path = os.path.join(PROJECT_ROOT, "data", "output", "multimodal_loaded_output.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pipeline.add_operation(MultiModalSavingOperation({
        "output_path": output_path,
        "format": "json"
    }))

    result = pipeline.run()
    print(f"自动检测加载完成，共 {result.dataset.count()} 条数据")
    
    # 输出加载的数据样例
    print("\n方式1加载数据样例:")
    for i, item in enumerate(result.dataset.iter_rows()):
        print(f"  记录 {i+1}: {item}")
        if i >= 2:
            break
    
    pipeline.cleanup()
    
    # 方式2: 指定模态
    print("\n方式2: 指定文本模态")
    pipeline2 = MultimodalPipeline(
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )
    
    pipeline2.add_operation(MultiModalLoadingOperation({
        "data_paths": [DATA_FILE],
        "modalities": ["text"]
    }))
    
    result2 = pipeline2.run()
    print(f"指定模态加载完成，共 {result2.dataset.count()} 条数据")
    pipeline2.cleanup()
    
    return result


if __name__ == "__main__":
    example_multi_modal_loading()

shutdown_ray()

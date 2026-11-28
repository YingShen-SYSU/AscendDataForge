"""Fusion OP 功能演示示例"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.cleaning import InvalidDataRemovalOperation
from multimodal_data_processor.operations.filtering import QualityBasedFilterOperation
from multimodal_data_processor.operations.formatting import UniformFormatConversionOperation
from multimodal_data_processor.operations.common.fusion_operator import FusionOperation


def demonstrate_fusion_op():
    """演示 Fusion OP 的使用方法"""
    
    print("=== Fusion OP 功能演示 ===")
    
    # 创建一些基本操作
    clean_op = InvalidDataRemovalOperation({"threshold": 0.8})
    filter_op = QualityBasedFilterOperation({"min_quality_score": 0.7})
    format_op = UniformFormatConversionOperation({"target_format": "json"})
    
    # 创建融合操作 - 将三个操作合并为一个原子操作
    fused_operation = FusionOperation([
        clean_op,
        filter_op,
        format_op
    ])
    
    print(f"创建的融合操作包含: {fused_operation.get_operation_names()}")
    
    # 创建流水线并添加融合操作
    pipeline = MultimodalPipeline()
    pipeline.add_operation(fused_operation)
    
    print(f"流水线中的操作: {[op.name for op in pipeline.operations]}")
    
    # 展示单独操作与融合操作的对比
    print("\n--- 对比: 单独操作 vs 融合操作 ---")
    
    # 单独操作方式
    separate_pipeline = MultimodalPipeline()
    separate_pipeline.add_operation('invalid_data_removal', {"threshold": 0.8})
    separate_pipeline.add_operation('quality_based_filter', {"min_quality_score": 0.7})
    separate_pipeline.add_operation('uniform_format_conversion', {"target_format": "json"})
    
    print(f"单独操作流水线: {[op.name for op in separate_pipeline.operations]}")
    
    # 融合操作方式
    fused_pipeline = MultimodalPipeline()
    fused_op = FusionOperation([
        InvalidDataRemovalOperation({"threshold": 0.8}),
        QualityBasedFilterOperation({"min_quality_score": 0.7}),
        UniformFormatConversionOperation({"target_format": "json"})
    ])
    fused_pipeline.add_operation(fused_op)
    
    print(f"融合操作流水线: {[op.name for op in fused_pipeline.operations]}")
    
    print("\nFusion OP 的主要优势:")
    print("1. 性能优化: 减少中间数据传输和存储开销")
    print("2. 原子性: 确保多个操作作为一个单元执行")
    print("3. 简化流水线: 减少流水线中的操作数量")
    print("4. 可复用性: 预定义的常用操作组合可以重复使用")


if __name__ == "__main__":
    demonstrate_fusion_op()
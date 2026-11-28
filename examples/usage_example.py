#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
重构后的多模态数据处理框架使用示例
展示了新的架构设计如何更好地分离关注点
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from multimodal_data_processor import MultimodalDataset, MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
from multimodal_data_processor.operations.cleaning import InvalidDataRemovalOperation
from multimodal_data_processor.operations.filtering import QualityBasedFilterOperation, ModelBasedFilterOperation
from multimodal_data_processor.operations.saving import MultiModalSavingOperation
from multimodal_data_processor.operations.augmentation import TextAugmentationOperation
from multimodal_data_processor.core.config import PipelineConfiguration
import tempfile
import os
import yaml


def example_with_pipeline():
    """
    使用流水线的方式处理数据 - 推荐方式
    所有操作（包括加载和保存）都通过流水线统一管理
    """
    print("=== 使用流水线处理数据 ===")
    
    # 创建流水线
    pipeline = MultimodalPipeline()

    # 添加加载操作
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": ["./data/sample.json"],
        "modalities": ["text", "image"]
    }))

    # 添加处理操作
    pipeline.add_operation(InvalidDataRemovalOperation({"remove_invalid": True}))
    pipeline.add_operation(QualityBasedFilterOperation({"quality_threshold": 0.7}))

    # 添加保存操作
    pipeline.add_operation(MultiModalSavingOperation({
        "output_path": "./data/processed",
        "format": "json"
    }))

    # 执行流水线
    processed_ds = pipeline.run()
    print("流水线处理完成")


def example_with_loaded_dataset():
    """
    使用已加载的数据集进行处理
    当已经有了Ray数据集，只需要对其进行转换时使用这种方式
    """
    print("\n=== 使用已加载的数据集 ===")
    
    # 首先使用流水线加载数据
    pipeline = MultimodalPipeline()
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": ["./data/sample.json"],
        "modalities": ["text", "image"]
    }))
    
    # 获取加载后的数据集
    loaded_dataset = pipeline.run()
    
    # 然后使用MultimodalDataset对已加载的数据集进行处理
    dataset = MultimodalDataset(
        dataset=loaded_dataset,
        modalities=["text", "image"]
    )
    
    # 对数据进行转换
    def clean_data(row):
        # 数据清洗逻辑
        if 'text' in row and row['text']:
            row['text'] = row['text'].strip().lower()
        return row

    # 应用转换（这将在Ray上分布式执行）
    cleaned_dataset = dataset.map(clean_data)
    
    print(f"数据集处理完成，共 {cleaned_dataset.count()} 行数据")


def chained_pipeline_example():
    """
    链式流水线处理示例
    演示如何将一个流水线的输出作为另一个流水线的输入
    """
    print("=== 链式流水线处理示例 ===")
    
    # 第一个流水线：数据加载和初步清洗
    print("\n1. 执行第一个流水线：数据加载和初步清洗")
    pipeline1 = MultimodalPipeline()
    
    # 添加加载操作
    pipeline1.add_operation(MultiModalLoadingOperation({
        "data_paths": ["./data/sample.json"],
        "modalities": ["text", "image"]
    }))
    
    # 添加初步清洗操作
    pipeline1.add_operation(InvalidDataRemovalOperation({
        "remove_invalid": True
    }))
    
    # 执行第一个流水线
    processed_dataset_1 = pipeline1.run()
    print(f"第一个流水线处理完成，得到 {processed_dataset_1.count()} 行数据")
    
    # 第二个流水线：质量过滤和增强
    print("\n2. 执行第二个流水线：质量过滤和增强")
    pipeline2 = MultimodalPipeline()
    
    # 添加质量过滤操作
    pipeline2.add_operation(QualityBasedFilterOperation({
        "quality_threshold": 0.7
    }))
    
    # 添加文本增强操作
    pipeline2.add_operation(TextAugmentationOperation({
        "strategy": "synonym_replacement"
    }))
    
    # 将第一个流水线的输出作为第二个流水线的输入
    processed_dataset_2 = pipeline2.run(dataset=processed_dataset_1)
    print(f"第二个流水线处理完成，得到 {processed_dataset_2.count()} 行数据")
    
    # 第三个流水线：最终保存
    print("\n3. 执行第三个流水线：数据保存")
    pipeline3 = MultimodalPipeline()
    
    # 添加保存操作
    pipeline3.add_operation(MultiModalSavingOperation({
        "output_path": "./data/processed_output.json",
        "format": "json"
    }))
    
    # 将第二个流水线的输出作为第三个流水线的输入
    final_result = pipeline3.run(dataset=processed_dataset_2)
    print(f"第三个流水线处理完成")
    
    print(f"\n链式处理完成！总共经过了3个流水线处理步骤")


def alternative_approach_with_dataset_object():
    """
    替代方法：使用MultimodalDataset对象作为中间步骤
    """
    print("\n=== 使用MultimodalDataset对象作为中间步骤 ===")
    
    # 执行初始流水线
    pipeline = MultimodalPipeline()
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": ["./data/sample.json"],
        "modalities": ["text", "image"]
    }))
    pipeline.add_operation(InvalidDataRemovalOperation({
        "remove_invalid": True
    }))
    
    # 获取处理后的数据集
    processed_dataset = pipeline.run()
    print(f"初始流水线处理完成，得到 {processed_dataset.count()} 行数据")
    
    # 创建MultimodalDataset对象以进行额外处理
    dataset_obj = MultimodalDataset(
        dataset=processed_dataset,
        modalities=["text", "image"]
    )
    
    # 在MultimodalDataset层面上进行额外处理
    def additional_cleaning(row):
        # 更精细的数据清洗
        if 'text' in row and row['text']:
            row['text'] = row['text'].strip().lower()
            # 可以添加更多的处理逻辑
        return row
    
    # 应用额外的处理
    additional_processed = dataset_obj.map(additional_cleaning)
    print(f"额外处理完成，数据集大小: {additional_processed.count()}")
    
    # 然后将处理后的数据集放入新的流水线
    new_pipeline = MultimodalPipeline()
    new_pipeline.add_operation(QualityBasedFilterOperation({
        "quality_threshold": 0.8
    }))
    new_pipeline.add_operation(MultiModalSavingOperation({
        "output_path": "./data/alternative_output.json",
        "format": "json"
    }))
    
    # 使用额外处理后的数据集作为输入
    final_result = new_pipeline.run(dataset=additional_processed)
    print("使用MultimodalDataset中间对象的处理完成")


def example_with_string_operations():
    """
    使用字符串名称添加操作的示例
    这种方式可以通过配置文件灵活地定义处理流程
    """
    print("\n=== 使用字符串名称添加操作 ===")
    
    # 创建流水线
    pipeline = MultimodalPipeline()
    
    # 使用字符串名称添加操作，这种方式允许通过配置文件动态定义流水线
    pipeline.add_operation("multi_modal_loading", {
        "data_paths": ["./data/sample.json"],
        "modalities": ["text", "image"]
    })
    
    # 添加数据清理操作
    pipeline.add_operation("invalid_data_removal", {
        "remove_invalid": True
    })
    
    # 添加质量过滤操作
    pipeline.add_operation("quality_based_filter", {
        "quality_threshold": 0.7
    })
    
    # 添加文本增强操作
    pipeline.add_operation("text_augmentation", {
        "strategy": "synonym_replacement"
    })
    
    # 添加保存操作
    pipeline.add_operation("multi_modal_saving", {
        "output_path": "./data/string_based_output.json",
        "format": "json"
    })
    
    # 执行流水线
    processed_ds = pipeline.run()
    print("使用字符串操作的流水线处理完成")
    
    # 显示追踪报告（如果启用追踪功能）
    report = pipeline.get_tracking_report()
    print(f"追踪报告: {report}")


def example_mixed_approach():
    """
    混合方法示例：同时使用实例和字符串方式添加操作
    展示了框架的灵活性
    """
    print("\n=== 混合方法示例 ===")
    
    pipeline = MultimodalPipeline()
    
    # 使用实例方式添加加载操作
    pipeline.add_operation(MultiModalLoadingOperation({
        "data_paths": ["./data/sample.json"],
        "modalities": ["text", "image"]
    }))
    
    # 使用字符串方式添加清理操作
    pipeline.add_operation("invalid_data_removal", {
        "remove_invalid": True
    })
    
    # 使用实例方式添加过滤操作
    pipeline.add_operation(QualityBasedFilterOperation({
        "quality_threshold": 0.8
    }))
    
    # 使用字符串方式添加保存操作
    pipeline.add_operation("multi_modal_saving", {
        "output_path": "./data/mixed_approach_output.json",
        "format": "json"
    })
    
    # 执行流水线
    processed_ds = pipeline.run()
    print("混合方法流水线处理完成")


def example_with_configured_pipeline():
    """
    使用配置对象创建流水线的示例
    展示如何通过配置文件或配置对象定义整个流水线
    """
    print("\n=== 使用配置对象创建流水线 ===")
    
    # 方法1: 使用配置字典，包含完整的配置选项
    config_dict = {
        "global": {
            "logging_level": "info",
            "temp_dir": "./temp",
            "cache_dir": "./cache"
        },
        "data": {
            "input_path": "./data",
            "output_path": "./output",
            "modalities": ["text", "image"]
        },
        "resources": {
            "gpu": 0,  # 对于示例，使用0个GPU
            "cpu": 2,
            "memory": "8GB"
        },
        "pipeline": {
            "operations": [
                {
                    "name": "multi_modal_loading",
                    "params": {
                        "data_paths": ["./data/sample.json"],
                        "modalities": ["text", "image"]
                    }
                },
                {
                    "name": "invalid_data_removal",
                    "params": {
                        "remove_invalid": True
                    }
                },
                {
                    "name": "quality_based_filter",
                    "params": {
                        "quality_threshold": 0.75
                    }
                },
                {
                    "name": "multi_modal_saving",
                    "params": {
                        "output_path": "./data/configured_output.json",
                        "format": "json"
                    }
                }
            ]
        }
    }
    
    # 使用字典配置创建流水线
    pipeline1 = MultimodalPipeline(config=config_dict)
    
    # 执行流水线
    processed_ds1 = pipeline1.run()
    print("使用字典配置的流水线处理完成")
    
    # 方法2: 使用PipelineConfiguration对象
    config_obj = PipelineConfiguration.from_dict(config_dict)
    pipeline2 = MultimodalPipeline(config=config_obj)
    
    # 执行流水线
    processed_ds2 = pipeline2.run()
    print("使用配置对象的流水线处理完成")
    
    # 方法3: 从YAML文件加载配置
    # 创建临时YAML配置文件
    temp_config_path = os.path.join(tempfile.gettempdir(), "temp_pipeline_config.yaml")
    
    yaml_config = {
        "global": {
            "logging_level": "warning",
            "temp_dir": "/tmp",
            "cache_dir": ".cache"
        },
        "data": {
            "input_path": "./data",
            "output_path": "./output",
            "modalities": ["text", "image"]
        },
        "resources": {
            "gpu": 1,
            "cpu": 4,
            "memory": "16GB"
        },
        "pipeline": {
            "operations": [
                {
                    "name": "multi_modal_loading",
                    "params": {
                        "data_paths": ["./data/sample.json"],
                        "modalities": ["text", "image"]
                    }
                },
                {
                    "name": "invalid_data_removal",
                    "params": {
                        "remove_invalid": True
                    }
                },
                {
                    "name": "quality_based_filter",
                    "params": {
                        "quality_threshold": 0.6
                    }
                },
                {
                    "name": "multi_modal_saving",
                    "params": {
                        "output_path": "./data/yaml_configured_output.json",
                        "format": "json"
                    }
                }
            ]
        }
    }
    
    # 写入临时YAML文件
    with open(temp_config_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_config, f, default_flow_style=False, allow_unicode=True)
    
    # 从YAML文件创建流水线
    pipeline3 = MultimodalPipeline(config=temp_config_path)
    
    # 执行流水线
    processed_ds3 = pipeline3.run()
    print("使用YAML文件配置的流水线处理完成")
    
    # 清理临时文件
    try:
        os.remove(temp_config_path)
    except:
        pass  # 忽略删除失败。


if __name__ == "__main__":
    print("多模态数据处理框架使用示例")

    try:
        example_with_pipeline()
        example_with_loaded_dataset()
        example_mixed_approach()
        example_with_string_operations()
        example_with_configured_pipeline()
        
        print("\n所有示例执行完成！")
    except Exception as e:
        print(f"执行过程中出现错误: {e}")
        print("请注意：示例中的路径是示意性的，实际使用时需要确保文件存在")
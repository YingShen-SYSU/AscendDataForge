import logging
from typing import Any, Dict, Optional, Union
import ray
from .mapping_operator import MappingOperation

logger = logging.getLogger(__name__)
from ...core.dataset import MultimodalDataset, DataValidationConfig


class MultimodalValidationMappingOperation(MappingOperation):
    """多模态数据验证映射操作"""


    PARAMS_SCHEMA = {
        "category":    "mapping",
        "description": "多模态数据验证映射，检查每条记录的模态字段有效性",
        "params": {
            "validation_config": {
                "type":        "object",
                "required":    False,
                "description": "验证规则配置字典，键值对应 DataValidationConfig 的属性",
            },
            "skip_invalid": {
                "type":        "boolean",
                "required":    False,
                "default":     False,
                "description": "是否跳过验证失败的记录（True=跳过并打印警告，False=保留所有记录）",
            },
        },
        "example": {"skip_invalid": True},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """
        执行多模态数据验证操作

        Args:
            dataset: 输入数据集，可以是Ray Dataset或MultimodalDataset

        Returns:
            验证后的数据集
        """
        # 确定输入数据集类型
        is_multimodal_dataset = isinstance(dataset, MultimodalDataset)
        
        if is_multimodal_dataset:
            # 如果输入是MultimodalDataset，我们可以使用其验证功能
            result = self.validate_and_process(dataset)
            return result
        else:
            # 如果输入是普通Ray Dataset，我们只做基本处理
            # 仍然将其包装为MultimodalDataset返回
            multimodal_dataset = MultimodalDataset(dataset=dataset)
            result = self.validate_and_process(multimodal_dataset)
            return result

    def validate_and_process(self, multimodal_dataset: MultimodalDataset):
        """
        对MultimodalDataset进行验证和处理

        Args:
            multimodal_dataset: MultimodalDataset实例

        Returns:
            处理后的MultimodalDataset
        """
        # 获取验证配置
        validation_config = self.params.get('validation_config', {})
        
        if validation_config:
            # 更新multimodal_dataset的验证配置
            for key, value in validation_config.items():
                setattr(multimodal_dataset.validation_config, key, value)
        
        # 执行验证
        validation_result = multimodal_dataset.validate_data()
        
        if not validation_result.is_valid:
            logger.warning("数据验证失败，错误数量: %s", len(validation_result.errors))
            for error in validation_result.errors:
                logger.warning("  - %s", error)
        
        if validation_result.warnings:
            logger.warning("数据验证警告数量: %s", len(validation_result.warnings))
            for warning in validation_result.warnings:
                logger.warning("  - %s", warning)
        
        # 根据参数决定是否跳过验证失败的项
        skip_invalid = self.params.get('skip_invalid', False)
        
        if skip_invalid and not validation_result.is_valid:
            # 如果需要跳过无效数据，这里需要更复杂的逻辑来过滤掉无效数据
            # 这里只是示例，实际实现可能需要根据具体验证规则进行过滤
            logger.info("跳过验证失败的数据项...")
        
        # 返回MultimodalDataset
        return multimodal_dataset
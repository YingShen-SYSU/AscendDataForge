from typing import Any, Dict, Optional
from .saving_operator import SavingOperation
from ...utils.io.data_saver_factory import DataSaverFactory
from ...core.dataset import MultimodalDataset


class MultiModalSavingOperation(SavingOperation):
    """多模态数据保存操作"""


    PARAMS_SCHEMA = {
        "category":    "saving",
        "description": "将多模态数据集保存到指定路径",
        "params": {
            "output_path": {
                "type":        "string",
                "required":    True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type":        "string",
                "required":    False,
                "description": "输出格式（json / parquet / csv 等）",
            },
        },
        "example": {"output_path": "./data/processed", "format": "json"},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """保存多模态数据"""
        output_path = self.params.get("output_path")
        format_type = self.params.get("format")
        
        if not output_path:
            raise ValueError("MultiModalSavingOperation requires 'output_path' parameter")
        
        # 使用DataSaverFactory进行保存
        ray_dataset = dataset.dataset if isinstance(dataset, MultimodalDataset) else dataset
        DataSaverFactory.save_dataset(ray_dataset, output_path, format_type)
        
        # 返回原MultimodalDataset（保存不修改数据）
        return dataset
        return dataset  # 保存操作通常返回原始数据集
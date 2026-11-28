from typing import Any, Dict, Optional
from .saving_operator import SavingOperation
from ...utils.io.data_saver_factory import DataSaverFactory
from ...core.dataset import MultimodalDataset


class AudioSavingOperation(SavingOperation):
    """音频数据保存操作"""


    PARAMS_SCHEMA = {
        "category":    "saving",
        "description": "将音频数据集保存到指定路径",
        "params": {
            "output_path": {
                "type":        "string",
                "required":    True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type":        "string",
                "required":    False,
                "description": "输出格式",
            },
        },
        "example": {"output_path": "./data/output_audios"},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """保存音频数据。"""
        output_path = self.params.get("output_path")
        format_type = self.params.get("format", "parquet")

        if not output_path:
            raise ValueError("AudioSavingOperation requires 'output_path' parameter")

        ray_dataset = dataset.dataset if isinstance(dataset, MultimodalDataset) else dataset
        DataSaverFactory.save_dataset(ray_dataset, output_path, format_type)

        # 保存操作返回原始数据集（不变）
        return dataset
from typing import Any, Dict, Optional, List, Union
from .loading_operator import LoadingOperation
from ...utils.io.data_loader_factory import DataLoaderFactory
from ...core.dataset import MultimodalDataset


class TextLoadingOperation(LoadingOperation):
    """文本数据加载操作"""


    PARAMS_SCHEMA = {
        "category":    "loading",
        "description": "从本地路径加载文本数据，支持 .txt / .json / .jsonl / .csv",
        "params": {
            "data_paths": {
                "type":        "array",
                "items":       {"type": "string"},
                "required":    True,
                "description": "文本文件路径列表，支持 .txt .json .jsonl .csv",
            },
        },
        "example": {"data_paths": ["./data/sample.json"]},
    }

    def execute(self, dataset: Optional[MultimodalDataset] = None) -> MultimodalDataset:
        """加载文本数据并返回MultimodalDataset"""
        if dataset is not None:
            # 如果已有数据集，返回它
            return dataset

        data_paths = self.params.get("data_paths", [])
        if isinstance(data_paths, str):
            data_paths = [data_paths]

        if not data_paths:
            raise ValueError("TextLoadingOperation requires 'data_paths' parameter")

        # 过滤出文本文件
        text_paths = [path for path in data_paths
                     if any(path.lower().endswith(ext) for ext in ['.txt', '.json', '.jsonl', '.csv'])]

        if not text_paths:
            raise ValueError("No text files found in provided paths")

        # 使用DataLoaderFactory加载Ray Dataset
        ray_dataset = DataLoaderFactory.load_dataset(text_paths)

        # 包装为MultimodalDataset并返回
        return MultimodalDataset(
            dataset=ray_dataset,
            modalities=["text"]
        )
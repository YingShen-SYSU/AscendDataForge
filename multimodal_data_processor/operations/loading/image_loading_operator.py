from typing import Any, Dict, Optional, List, Union
from .loading_operator import LoadingOperation
from ...utils.io.data_loader_factory import DataLoaderFactory
from ...core.dataset import MultimodalDataset


class ImageLoadingOperation(LoadingOperation):
    """图像数据加载操作"""


    PARAMS_SCHEMA = {
        "category":    "loading",
        "description": "从本地路径加载图像数据，支持 .jpg / .png / .bmp / .tiff / .webp / .gif / .svg",
        "params": {
            "data_paths": {
                "type":        "array",
                "items":       {"type": "string"},
                "required":    True,
                "description": "图像文件路径列表",
            },
        },
        "example": {"data_paths": ["./data/images/"]},
    }

    def execute(self, dataset: Optional[MultimodalDataset] = None) -> MultimodalDataset:
        """加载图像数据。

        目录展开逻辑统一由 DataLoaderFactory 处理，
        本方法仅负责调用并包装为 MultimodalDataset。
        """
        if dataset is not None:
            return dataset

        data_paths = self.params.get("data_paths", [])
        if isinstance(data_paths, str):
            data_paths = [data_paths]

        if not data_paths:
            raise ValueError("ImageLoadingOperation requires 'data_paths' parameter")

        # 统一由 DataLoaderFactory 处理目录展开 + 模态检测
        ray_dataset = DataLoaderFactory.load_dataset(data_paths)
        return MultimodalDataset(dataset=ray_dataset, modalities=["image"])
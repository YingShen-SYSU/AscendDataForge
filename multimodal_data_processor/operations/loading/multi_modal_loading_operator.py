from typing import Any, Dict, Optional, List, Union
from .loading_operator import LoadingOperation
from ...utils.io.data_loader_factory import DataLoaderFactory
from ...core.dataset import MultimodalDataset


class MultiModalLoadingOperation(LoadingOperation):
    """多模态数据加载操作"""


    PARAMS_SCHEMA = {
        "category":    "loading",
        "description": "加载多模态数据，自动检测文件类型或按指定模态过滤",
        "params": {
            "data_paths": {
                "type":        "array",
                "items":       {"type": "string"},
                "required":    True,
                "description": "数据文件路径列表",
            },
            "modalities": {
                "type":        "array",
                "items":       {"type": "string", "enum": ["text", "image", "audio", "video"]},
                "required":    False,
                "description": "指定要加载的模态类型；为空则自动检测",
            },
        },
        "example": {"data_paths": ["./data/sample.json"], "modalities": ["text"]},
    }

    def execute(self, dataset: Optional[MultimodalDataset] = None) -> MultimodalDataset:
        """加载多模态数据"""
        if dataset is not None:
            # 如果已有数据集，返回它
            return dataset
            
        data_paths = self.params.get("data_paths", [])
        modalities = self.params.get("modalities", [])
        
        if isinstance(data_paths, str):
            data_paths = [data_paths]
        
        if not data_paths:
            raise ValueError("MultiModalLoadingOperation requires 'data_paths' parameter")
        
        # 如果没有指定模态，使用DataLoaderFactory自动检测
        if not modalities:
            ray_dataset = DataLoaderFactory.load_dataset(data_paths)
            return MultimodalDataset(ray_dataset)
        else:
            # 如果指定了模态，按模态过滤路径
            filtered_paths = []
            modality_extensions = {
                "text": [".txt", ".json", ".jsonl", ".csv"],
                "image": [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".gif", ".svg"],
                "video": [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"],
                "audio": [".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".wma"]
            }
            
            for modality in modalities:
                if modality in modality_extensions:
                    extensions = modality_extensions[modality]
                    modality_paths = [path for path in data_paths 
                                     if any(path.lower().endswith(ext) for ext in extensions)]
                    filtered_paths.extend(modality_paths)
            
            if not filtered_paths:
                raise ValueError("No valid data paths found for specified modalities")

            ray_dataset = DataLoaderFactory.load_dataset(filtered_paths)
            # 如果加载的是视频，添加video_path列以保留原始文件路径
            if "video" in modalities:
                ray_dataset = ray_dataset.add_column(
                    "video_path",
                    lambda _: filtered_paths
                )
            return MultimodalDataset(ray_dataset)
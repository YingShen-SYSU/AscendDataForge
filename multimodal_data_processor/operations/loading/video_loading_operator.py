from typing import Any, Dict, Optional, List, Union
from .loading_operator import LoadingOperation
from ...utils.io.data_loader_factory import DataLoaderFactory
from ...core.dataset import MultimodalDataset


class VideoLoadingOperation(LoadingOperation):
    """视频数据加载操作"""


    PARAMS_SCHEMA = {
        "category":    "loading",
        "description": "从本地路径加载视频数据，支持 .mp4 / .avi / .mov / .mkv / .webm 等",
        "params": {
            "data_paths": {
                "type":        "array",
                "items":       {"type": "string"},
                "required":    True,
                "description": "视频文件路径列表",
            },
        },
        "example": {"data_paths": ["./data/videos/"]},
    }

    def execute(self, dataset: Optional[MultimodalDataset] = None) -> MultimodalDataset:
        """加载视频数据"""
        if dataset is not None:
            # 如果已有数据集，返回它
            return dataset
            
        data_paths = self.params.get("data_paths", [])
        if isinstance(data_paths, str):
            data_paths = [data_paths]
        
        if not data_paths:
            raise ValueError("VideoLoadingOperation requires 'data_paths' parameter")
        
        # 收集所有视频文件
        import os
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv', '.m4v']
        video_paths = []
        
        for path in data_paths:
            if os.path.isfile(path) and any(path.lower().endswith(ext) for ext in video_extensions):
                video_paths.append(path)
            elif os.path.isdir(path):
                for filename in os.listdir(path):
                    if any(filename.lower().endswith(ext) for ext in video_extensions):
                        video_paths.append(os.path.join(path, filename))
        
        if not video_paths:
            raise ValueError("No video files found in provided paths")

        # 使用DataLoaderFactory处理读取
        ray_dataset = DataLoaderFactory.load_dataset(video_paths)
        # 添加video_path列以保留原始文件路径（ray.data.read_videos不保留路径信息）
        ray_dataset = ray_dataset.add_column(
            "video_path",
            lambda _: video_paths
        )
        return MultimodalDataset(dataset=ray_dataset, modalities=["video"])
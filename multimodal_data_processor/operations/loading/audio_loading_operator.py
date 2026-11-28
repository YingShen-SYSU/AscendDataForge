from typing import Any, Dict, Optional, List, Union
from .loading_operator import LoadingOperation
from ...utils.io.data_loader_factory import DataLoaderFactory
from ...core.dataset import MultimodalDataset


class AudioLoadingOperation(LoadingOperation):
    """音频数据加载操作"""


    PARAMS_SCHEMA = {
        "category":    "loading",
        "description": "从本地路径加载音频数据，支持 .mp3 / .wav / .aac / .flac / .ogg 等",
        "params": {
            "data_paths": {
                "type":        "array",
                "items":       {"type": "string"},
                "required":    True,
                "description": "音频文件路径列表",
            },
        },
        "example": {"data_paths": ["./data/audios/"]},
    }

    def execute(self, dataset: Optional[MultimodalDataset] = None) -> MultimodalDataset:
        """加载音频数据"""
        if dataset is not None:
            # 如果已有数据集，返回它
            return dataset
            
        data_paths = self.params.get("data_paths", [])
        if isinstance(data_paths, str):
            data_paths = [data_paths]
        
        if not data_paths:
            raise ValueError("AudioLoadingOperation requires 'data_paths' parameter")
        
        # 收集所有音频文件
        import os
        audio_extensions = ['.mp3', '.wav', '.aac', '.flac', '.ogg', '.m4a', '.wma']
        audio_paths = []

        for path in data_paths:
            if os.path.isfile(path) and any(path.lower().endswith(ext) for ext in audio_extensions):
                audio_paths.append(path)
            elif os.path.isdir(path):
                for filename in os.listdir(path):
                    if any(filename.lower().endswith(ext) for ext in audio_extensions):
                        audio_paths.append(os.path.join(path, filename))

        if not audio_paths:
            raise ValueError("No audio files found in provided paths")
        
        # 使用DataLoaderFactory处理读取
        ray_dataset = DataLoaderFactory.load_dataset(audio_paths)
        # 添加path列以保留原始文件路径（ray.data.read_audio不保留路径信息）
        ray_dataset = ray_dataset.add_column(
            "path",
            lambda _: audio_paths
        )
        return MultimodalDataset(dataset=ray_dataset, modalities=["audio"])
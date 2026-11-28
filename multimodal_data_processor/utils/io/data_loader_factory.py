"""
数据加载器工厂，用于动态选择适当的Ray数据读取方法
"""
import logging
import json

logger = logging.getLogger(__name__)
import mimetypes
import os
from typing import Dict, Any, List, Union, Callable

import ray
from ray.data import Dataset


class DataLoaderFactory:
    """数据加载器工厂类，根据文件类型和模态动态选择加载方法。

    load_dataset() 的执行流程：
      _normalize_paths → _group_by_modality → _load_each_group → _merge_datasets
    """

    # 文件扩展名到模态类型的映射
    EXTENSION_TO_MODALITY = {
        # 图像格式
        ".jpg": "image", ".jpeg": "image", ".png": "image",
        ".bmp": "image", ".tiff": "image", ".tif": "image",
        ".webp": "image", ".gif": "image", ".svg": "image",
        # 音频格式
        ".mp3": "audio", ".wav": "audio", ".aac": "audio",
        ".flac": "audio", ".ogg": "audio", ".m4a": "audio",
        ".wma": "audio", ".opus": "audio", ".aiff": "audio",
        ".alac": "audio", ".amr": "audio", ".ra": "audio",
        ".rm": "audio", ".au": "audio", ".mid": "audio",
        ".midi": "audio", ".pcm": "audio", ".caf": "audio",
        # 视频格式
        ".mp4": "video", ".avi": "video", ".mov": "video",
        ".mkv": "video", ".webm": "video", ".flv": "video",
        ".wmv": "video", ".m4v": "video", ".3gp": "video",
        ".mpeg": "video", ".mpg": "video", ".ts": "video",
        ".ogv": "video", ".rmvb": "video", ".vob": "video",
        ".asf": "video", ".f4v": "video", ".m2ts": "video",
        ".mts": "video", ".divx": "video", ".xvid": "video",
        ".mxf": "video",
        # 文本格式
        ".txt": "text", ".json": "text", ".jsonl": "text",
        ".csv": "text", ".tsv": "text", ".xml": "text",
        ".html": "text", ".htm": "text", ".md": "text",
        ".rst": "text", ".rtf": "text",
    }

    # 模态到Ray读取方法的映射
    MODALITY_TO_READER = {
        "image": "read_images",
        "audio": "read_audio",
        "video": "read_videos",
        "text": "read_text_or_structured",
    }

    # ── 目录展开 ──────────────────────────────────────────────────────────────

    @classmethod
    def _expand_directory(cls, path: str) -> List[str]:
        """将目录路径递归展开为其中的数据文件路径列表。

        Args:
            path: 目录路径

        Returns:
            该目录下所有可识别模态的文件路径列表
        """
        import os
        expanded: List[str] = []
        for root, _, files in os.walk(path):
            for fname in files:
                full = os.path.join(root, fname)
                if cls.detect_modality(full) != "unknown":
                    expanded.append(full)
        return expanded

    # ── 公共 API ──────────────────────────────────────────────────────────────

    @classmethod
    def detect_modality(cls, path: str) -> str:
        """根据文件路径检测数据模态类型。"""
        _, ext = os.path.splitext(path.lower())
        return cls.EXTENSION_TO_MODALITY.get(ext, "unknown")

    @classmethod
    def get_reader_for_modality(cls, modality: str) -> Callable:
        """获取指定模态的读取方法。"""
        reader_method = cls.MODALITY_TO_READER.get(modality)
        if not reader_method:
            raise ValueError(f"Unsupported modality: {modality}")
        if reader_method == "read_text_or_structured":
            return cls._read_text_or_structured
        try:
            return getattr(ray.data, reader_method)
        except AttributeError:
            logger.warning("Warning: %s not available, falling back to generic reader", reader_method)
            return cls._fallback_reader

    @classmethod
    def load_dataset(cls, paths: Union[str, List[str]]) -> Dataset:
        """根据路径自动选择合适的读取方法加载并合并数据集。

        支持直接传入文件路径或目录路径（目录会被自动展开）。
        """
        import os
        normalized = cls._normalize_paths(paths)

        # 目录展开：统一在此时处理
        flat_paths: List[str] = []
        for p in normalized:
            if os.path.isdir(p):
                flat_paths.extend(cls._expand_directory(p))
            else:
                flat_paths.append(p)

        if not flat_paths:
            raise ValueError("No valid data paths found")

        groups = cls._group_by_modality(flat_paths)
        datasets = cls._load_each_group(groups)
        return cls._merge_datasets(datasets)

    @classmethod
    def create_multimodal_loader(cls, config: Dict[str, Any]) -> Callable:
        """根据配置创建多模态加载器函数。"""
        def multimodal_loader():
            return cls.load_dataset(config.get("data_paths", []))
        return multimodal_loader

    # ── load_dataset 分解步骤 ─────────────────────────────────────────────────

    @staticmethod
    def _normalize_paths(paths: Union[str, List[str]]) -> List[str]:
        """统一为列表形式。"""
        return [paths] if isinstance(paths, str) else list(paths)

    @classmethod
    def _group_by_modality(cls, paths: List[str]) -> Dict[str, List[str]]:
        """按模态类型将路径分组，忽略无法识别的路径。"""
        groups: Dict[str, List[str]] = {}
        for path in paths:
            modality = cls.detect_modality(path)
            if modality != "unknown":
                groups.setdefault(modality, []).append(path)
        return groups

    @classmethod
    def _load_each_group(cls, groups: Dict[str, List[str]]) -> List[Dataset]:
        """对每个模态组使用对应的读取方法，返回 Dataset 列表。"""
        datasets = []
        for modality, modality_paths in groups.items():
            datasets.append(cls._load_modality_group(modality, modality_paths))
        return datasets

    @classmethod
    def _load_modality_group(cls, modality: str, paths: List[str]) -> Dataset:
        """加载单个模态组的所有路径并合并为一个 Dataset。"""
        reader = cls.get_reader_for_modality(modality)
        if modality in ("image", "audio", "video"):
            try:
                return reader(paths)
            except Exception:
                # 逐个回退读取再合并
                datasets = [cls._fallback_reader(p) for p in paths]
                return datasets[0].union(*datasets[1:]) if len(datasets) > 1 else datasets[0]
        else:
            # 文本/结构化数据：逐个读取再合并
            datasets = [reader(p) for p in paths]
            return datasets[0].union(*datasets[1:]) if len(datasets) > 1 else datasets[0]

    @staticmethod
    def _merge_datasets(datasets: List[Dataset]) -> Dataset:
        """将多个 Dataset 合并为一个，列表为空时抛 ValueError。"""
        if not datasets:
            raise ValueError("No valid data paths found")
        if len(datasets) == 1:
            return datasets[0]
        return datasets[0].union(*datasets[1:])

    # ── 具体读取实现 ──────────────────────────────────────────────────────────

    @staticmethod
    def _read_text_or_structured(path: str) -> Dataset:
        """读取文本或结构化数据，自动识别 JSON / JSONL / CSV / Parquet / TXT。"""
        if path.endswith(".jsonl"):
            return ray.data.read_json(path)
        if path.endswith(".json"):
            return DataLoaderFactory._read_json_file(path)
        if path.endswith(".csv"):
            return ray.data.read_csv(path)
        if path.endswith(".parquet"):
            return ray.data.read_parquet(path)
        if path.endswith(".txt"):
            return ray.data.read_text(path)
        return ray.data.read_json(path)

    @staticmethod
    def _read_json_file(path: str) -> Dataset:
        """检测 JSON 文件格式（数组 vs NDJSON）并选择相应的读取方式。"""
        if DataLoaderFactory._is_json_array(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ray.data.from_items(data)
        return ray.data.read_json(path)

    @staticmethod
    def _is_json_array(path: str) -> bool:
        """判断 JSON 文件的根结构是否为数组（读第一个非空字符）。"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                for chunk in iter(lambda: f.read(64), ""):
                    stripped = chunk.lstrip()
                    if stripped:
                        return stripped[0] == "["
        except Exception:
            pass
        return False

    @staticmethod
    def _fallback_reader(path: str) -> Dataset:
        """通用回退读取方法，根据 MIME 类型尝试二进制或文本读取。"""
        mime_type, _ = mimetypes.guess_type(path)
        if mime_type and mime_type.startswith(("image/", "audio/", "video/")):
            return ray.data.read_binary_files(path)
        try:
            return ray.data.read_text(path)
        except Exception:
            return ray.data.read_json(path)

"""
数据保存器工厂，用于动态选择适当的Ray数据保存方法
"""
from typing import Dict, Any, List, Union
import ray
from ray.data import Dataset
import os
import numpy as np


class DataSaverFactory:
    """数据保存器工厂类，用于根据输出格式动态选择适当的保存方法"""

    # 格式到Ray保存方法的映射
    FORMAT_TO_SAVER = {
        'json': 'write_json',
        'parquet': 'write_parquet',
        'csv': 'write_csv',
        'text': 'write_text'
    }

    @classmethod
    def detect_format_from_path(cls, output_path: str) -> str:
        """
        从输出路径检测保存格式
        
        Args:
            output_path: 输出路径
            
        Returns:
            格式类型 ('json', 'parquet', 'csv', 'text')
        """
        _, ext = os.path.splitext(output_path.lower())
        format_map = {
            '.json': 'json',
            '.jsonl': 'json',
            '.parquet': 'parquet',
            '.csv': 'csv',
            '.txt': 'text'
        }
        return format_map.get(ext, 'json')  # 默认为json

    @classmethod
    def _prepare_tensor_columns(cls, dataset: Dataset) -> Dataset:
        """
        将numpy数组列转换为Ray Data的tensor格式，以保留多维形状
        
        Args:
            dataset: 输入数据集
            
        Returns:
            处理后的数据集，numpy数组列转换为tensor格式
        """
        # 检查schema以确定需要转换的列
        try:
            schema = dataset.schema()
            # 获取列名列表
            field_names = schema.names if hasattr(schema, 'names') else []
            field_types = {str(schema.field(name).type) for name in field_names}
        except Exception:
            return dataset
        
        # 获取numpy数组类型的列
        tensor_columns = [name for name in field_names 
                        if 'object' in str(schema.field(name).type).lower() 
                        or 'null' in str(schema.field(name).type).lower()]
        
        if not tensor_columns:
            return dataset
        
        # 使用map_batches转换numpy数组为tensor格式
        def convert_to_tensor(batch: dict) -> dict:
            for col in tensor_columns:
                if col in batch and batch[col] is not None:
                    arr = batch[col]
                    if isinstance(arr, np.ndarray):
                        # 保持numpy数组原样，Ray Data会自动处理
                        batch[col] = arr
            return batch
        
        try:
            return dataset.map_batches(convert_to_tensor, batch_format='numpy')
        except Exception:
            return dataset

    @classmethod
    def save_dataset(cls, dataset: Dataset, output_path: str, format_type: str = None):
        """
        保存数据集到指定路径
        
        Args:
            dataset: 要保存的数据集
            output_path: 输出路径
            format_type: 格式类型，如果为None则从路径推断
        """
        if format_type is None:
            format_type = cls.detect_format_from_path(output_path)

        saver_method = cls.FORMAT_TO_SAVER.get(format_type)
        if not saver_method:
            raise ValueError(f"Unsupported format: {format_type}")

        # 创建输出目录（如果不存在）
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # 对于parquet格式，先确保tensor列正确处理
        if format_type == 'parquet':
            dataset = cls._prepare_tensor_columns(dataset)

        # 使用对应的保存方法
        saver = getattr(dataset, saver_method)
        saver(output_path)

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        """
        获取支持的保存格式列表
        
        Returns:
            支持的格式列表
        """
        return list(cls.FORMAT_TO_SAVER.keys())
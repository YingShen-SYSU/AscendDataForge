from typing import List, Dict, Any, Optional, Union
import ray
from ray.data import Dataset
try:
    from ray.data import read_images, read_audio, read_videos
except ImportError:
    # 保持向后兼容性
    pass
from pydantic import BaseModel, ValidationError, validator
from typing import Literal


class DataValidationConfig(BaseModel):
    """数据验证配置模型"""
    required_fields: Optional[List[str]] = []
    field_types: Optional[Dict[str, str]] = {}  # 字段类型映射
    text_min_length: Optional[int] = 1
    text_max_length: Optional[int] = 10000
    image_min_width: Optional[int] = 1
    image_min_height: Optional[int] = 1
    audio_min_duration: Optional[float] = 0.0
    video_min_duration: Optional[float] = 0.0


class ValidationResult(BaseModel):
    """验证结果模型"""
    is_valid: bool
    errors: List[str] = []
    warnings: List[str] = []


class MultimodalDataset:
    """多模态数据集类，代表分布式多模态数据集，专注于数据处理和管理"""

    def __init__(self, dataset: Dataset, modalities: List[str] = None, validation_config: Optional[DataValidationConfig] = None, **kwargs):
        """
        初始化多模态数据集

        Args:
            dataset: Ray数据集实例，必须提供
            modalities: 模态列表，如["text", "image", "video", "audio"]
            validation_config: 数据验证配置
            **kwargs: 额外参数
        """
        if dataset is None:
            raise ValueError("Dataset cannot be None. Use pipeline operations to load data.")
        
        self.dataset = dataset
        self.modalities = modalities or []
        self.validation_config = validation_config or DataValidationConfig()
        self.kwargs = kwargs

    def validate_data(self) -> ValidationResult:
        """验证数据集中的数据"""
        errors = []
        warnings = []
        
        # 检查必需字段
        if self.validation_config.required_fields:
            schema = self.dataset.schema()
            schema_fields = set(schema.names if hasattr(schema, 'names') else [])
            missing_fields = set(self.validation_config.required_fields) - schema_fields
            if missing_fields:
                errors.append(f"Missing required fields: {missing_fields}")

        # 尝试获取样本数据进行更详细的验证
        try:
            sample_row = self.dataset.take(1)[0] if self.dataset.count() > 0 else None
            if sample_row:
                # 验证文本长度等字段特定要求
                for field_name, field_type in (self.validation_config.field_types or {}).items():
                    if field_name in sample_row:
                        value = sample_row[field_name]
                        if field_type == "text":
                            if self.validation_config.text_min_length and len(str(value)) < self.validation_config.text_min_length:
                                errors.append(f"Text field '{field_name}' has length {len(str(value))} which is less than minimum {self.validation_config.text_min_length}")
                            if self.validation_config.text_max_length and len(str(value)) > self.validation_config.text_max_length:
                                warnings.append(f"Text field '{field_name}' has length {len(str(value))} which exceeds maximum {self.validation_config.text_max_length}")
        except Exception as e:
            warnings.append(f"Could not validate sample data: {str(e)}")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )

    def map(self, func):
        """应用转换函数"""
        return MultimodalDataset(self.dataset.map(func), self.modalities, self.validation_config)

    def filter(self, func):
        """应用过滤函数"""
        return MultimodalDataset(
            self.dataset.filter(func),
            self.modalities,
            self.validation_config,
            **self.kwargs
        )

    def map_batches(self, func, batch_size: Optional[int] = None, num_gpus: int = 0):
        """批量应用函数"""
        transformed_dataset = self.dataset.map_batches(
            func,
            batch_size=batch_size,
            num_gpus=num_gpus
        )
        return MultimodalDataset(
            transformed_dataset,
            self.modalities,
            self.validation_config,
            **self.kwargs
        )

    def shuffle(self):
        """打乱数据"""
        return MultimodalDataset(
            self.dataset.random_shuffle(),
            self.modalities,
            self.validation_config,
            **self.kwargs
        )

    def split(self, ratios: List[float]) -> List['MultimodalDataset']:
        """拆分数据集"""
        split_datasets = self.dataset.train_test_split(ratios)
        return [
            MultimodalDataset(
                ds,
                self.modalities,
                self.validation_config,
                **self.kwargs
            ) for ds in split_datasets
        ]

    def get_stats(self) -> Dict[str, Any]:
        """获取数据集统计信息"""
        stats = {
            "num_rows": self.dataset.count(),
            "modalities": self.modalities,
        }
        
        # 获取更多统计信息
        schema = self.dataset.schema()
        stats["schema"] = str(schema)
        
        return stats

    def distinct(self):
        """返回去重后的数据集"""
        return MultimodalDataset(
            self.dataset.distinct(),
            self.modalities,
            self.validation_config,
            **self.kwargs
        )
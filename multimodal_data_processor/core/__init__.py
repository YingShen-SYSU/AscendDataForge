"""
核心模块初始化
"""
from .config.config import PipelineConfiguration, GlobalConfig, OperationConfig, PipelineConfig, DataConfig, ResourcesConfig
from .dataset import MultimodalDataset, DataValidationConfig, ValidationResult
from .operation import Operation
from .operation_registry import OperationRegistry, register_operation
from .pipeline import MultimodalPipeline, DAGPipeline
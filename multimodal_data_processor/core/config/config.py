from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator
import yaml
from pathlib import Path


class GlobalConfig(BaseModel):
    """全局配置模型"""
    logging_level: str = Field(default="info", description="日志级别")
    temp_dir: Optional[str] = Field(default="/tmp", description="临时目录")
    cache_dir: Optional[str] = Field(default=".cache", description="缓存目录")
    # Ray 惰性求值控制：force_full_snapshot=True 时每步强制 count()（仅调试用）
    force_full_snapshot: bool = Field(
        default=False,
        description="强制每次操作后 count() 全量物化（破坏 Ray 惰性求值，仅调试用）",
    )


class OperationConfig(BaseModel):
    """单个操作配置模型"""
    name: str = Field(..., description="操作名称")
    params: Optional[Dict[str, Any]] = Field(default={}, description="操作参数")

    @field_validator('name', mode='before')
    @classmethod
    def validate_operation_name(cls, v):
        """验证操作名称格式"""
        if not v or not isinstance(v, str):
            raise ValueError("操作名称必须是非空字符串")
        return v


class PipelineConfig(BaseModel):
    """流水线配置模型"""
    operations: List[OperationConfig] = Field(default_factory=list, description="操作列表")


class DataConfig(BaseModel):
    """数据配置模型"""
    input_path: str = Field(..., description="输入路径")
    output_path: str = Field(..., description="输出路径")
    modalities: List[str] = Field(..., description="数据模态列表")


class ResourcesConfig(BaseModel):
    """资源配置模型"""
    gpu: Optional[int] = Field(default=0, description="GPU数量")
    npu: Optional[int] = Field(default=0, description="NPU数量 (华为Ascend)")
    cpu: Optional[int] = Field(default=1, description="CPU数量")
    memory: Optional[str] = Field(default="4GB", description="内存大小")
    # 方向四：自适应资源调度
    adaptive_scheduling: bool = Field(default=False, description="是否启用自适应资源调度")
    history_db_path: Optional[str] = Field(default=None, description="资源历史数据库路径")


class PipelineConfiguration(BaseModel):
    """完整的流水线配置模型"""
    global_config: Optional[GlobalConfig] = Field(alias="global", default=None, description="全局配置")
    pipeline: Optional[PipelineConfig] = Field(default=None, description="流水线配置（与 dag 二选一）")
    dag: Optional[Dict[str, Any]] = Field(default=None, description="DAG 配置（与 pipeline 二选一）")
    data: Optional[DataConfig] = Field(default=None, description="数据配置")
    resources: Optional[ResourcesConfig] = Field(default=None, description="资源配置")

    @field_validator('dag', mode='before')
    @classmethod
    def validate_dag_not_empty(cls, v):
        """如果配置了 dag 节点，则 entry_nodes 和 exit_nodes 不能为空。"""
        if v is not None:
            if not v.get('nodes'):
                raise ValueError("dag 配置需要包含 nodes 字段")
        return v

    @model_validator(mode='after')
    def validate_pipeline_or_dag(self):
        """pipeline 和 dag 不能同时配置，请二选一。"""
        if self.pipeline is not None and self.dag is not None:
            raise ValueError("pipeline 和 dag 不能同时配置，请二选一")
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> 'PipelineConfiguration':
        """从YAML文件加载配置"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls(**data)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'PipelineConfiguration':
        """从字典加载配置"""
        return cls(**config_dict)

    def to_yaml(self, yaml_path: Union[str, Path]):
        """保存配置到YAML文件"""
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.dict(by_alias=True), f, default_flow_style=False, allow_unicode=True)

    def dict(self, *args, **kwargs):
        """重写dict方法以支持别名"""
        if 'by_alias' not in kwargs:
            kwargs['by_alias'] = True
        return super().dict(*args, **kwargs)
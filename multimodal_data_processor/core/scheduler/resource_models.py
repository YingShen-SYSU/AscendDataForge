from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class OperationResourceProfile(BaseModel):
    """单次操作执行的资源使用快照。"""
    operation_name: str
    execution_time_ms: float
    cpu_usage_cores: float          # psutil 估算
    memory_usage_mb: float          # 峰值 RSS
    gpu_usage: float = 0.0          # 0-1，无 GPU 则 0
    input_rows: int = 0
    output_rows: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)


class OperationResourceStats(BaseModel):
    """历史统计（多次执行聚合）。"""
    operation_name: str
    sample_count: int
    avg_cpu_cores: float
    avg_memory_mb: float
    p90_memory_mb: float
    p90_execution_time_ms: float
    is_gpu_intensive: bool = False   # avg_gpu_usage > 0.5
    is_memory_intensive: bool = False  # avg_memory_mb > 2048


class OperationResourceHint(BaseModel):
    """用户手工声明的资源提示，优先级最高。"""
    num_cpus: Optional[float] = None
    num_gpus: Optional[float] = None
    memory_mb: Optional[float] = None
    max_parallelism: Optional[int] = None

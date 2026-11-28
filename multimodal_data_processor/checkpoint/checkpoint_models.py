"""
Checkpoint数据模型，用于保存和恢复数据处理流水线的状态
"""
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, computed_field
import uuid


class CheckpointStatus(Enum):
    """Checkpoint状态枚举"""
    ACTIVE = "active"          # 活跃状态，可用于恢复
    COMPLETED = "completed"    # 已完成，表示流水线成功完成
    FAILED = "failed"          # 失败，表示流水线执行失败
    EXPIRED = "expired"        # 过期，超过了保留期限


class CheckpointType(Enum):
    """Checkpoint类型枚举"""
    OPERATION_LEVEL = "operation_level"  # 操作级别：在每个操作完成后保存
    BATCH_LEVEL = "batch_level"          # 批次级别：在处理批次数据后保存
    TIME_BASED = "time_based"            # 时间基础：按时间间隔保存
    CUSTOM = "custom"                    # 自定义：根据用户定义的条件保存


class OperationState(BaseModel):
    """操作状态模型，记录单个操作的执行状态"""
    operation_id: str = Field(..., description="操作ID")
    operation_name: str = Field(..., description="操作名称")
    operation_type: str = Field(..., description="操作类型")
    start_time: datetime = Field(default_factory=datetime.now, description="开始时间")
    end_time: Optional[datetime] = Field(default=None, description="结束时间")
    status: str = Field(default="pending", description="执行状态")
    parameters: Optional[Dict[str, Any]] = Field(default=None, description="操作参数")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="元数据")
    output_location: Optional[str] = Field(default=None, description="输出数据存储位置")


class CheckpointMetadata(BaseModel):
    """Checkpoint元数据"""
    model_config = ConfigDict(
        use_enum_values=False,  # 保持 Enum 实例，方便代码中直接比较
        extra="ignore",         # 加载旧 checkpoint 时忽略已迁移为 computed_field 的字段
    )

    checkpoint_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Checkpoint ID")
    pipeline_id: str = Field(..., description="流水线ID")
    session_id: str = Field(..., description="会话ID")
    checkpoint_type: CheckpointType = Field(..., description="Checkpoint类型")
    status: CheckpointStatus = Field(default=CheckpointStatus.ACTIVE, description="Checkpoint状态")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    last_updated: datetime = Field(default_factory=datetime.now, description="最后更新时间")
    completed_operations: List[OperationState] = Field(default_factory=list, description="已完成的操作")
    remaining_operations: List[Dict[str, Any]] = Field(default_factory=list, description="剩余操作配置")
    data_location: Optional[str] = Field(default=None, description="数据存储位置")
    storage_path: str = Field(..., description="Checkpoint存储路径")
    total_operations: int = Field(default=0, description="总操作数")

    # ── 派生字段（从 completed_operations 自动计算，不再单独存储） ──────────

    @computed_field  # type: ignore[misc]
    @property
    def current_operation_index(self) -> int:
        """当前操作索引，等于已完成操作数。"""
        return len(self.completed_operations)

    @computed_field  # type: ignore[misc]
    @property
    def progress_percentage(self) -> float:
        """进度百分比，由 completed_operations 和 total_operations 自动计算。"""
        return (len(self.completed_operations) / max(self.total_operations, 1)) * 100

    # ── 状态变更方法 ──────────────────────────────────────────────────────────

    def update_status(self, status: CheckpointStatus) -> None:
        """更新 Checkpoint 状态。"""
        self.status = status
        self.last_updated = datetime.now()

    def add_completed_operation(self, operation_state: OperationState) -> None:
        """追加已完成的操作；进度由 computed_field 自动反映，无需手动同步。"""
        self.completed_operations.append(operation_state)
        self.last_updated = datetime.now()


class CheckpointConfig(BaseModel):
    """Checkpoint配置"""
    enabled: bool = Field(default=True, description="是否启用Checkpoint")
    auto_save_interval_ops: Optional[int] = Field(default=1, description="自动保存间隔（操作数）")
    auto_save_interval_time: Optional[int] = Field(default=None, description="自动保存间隔（秒）")
    max_checkpoints_to_keep: int = Field(default=5, description="最大保留Checkpoint数")
    checkpoint_dir: str = Field(default="./checkpoints", description="Checkpoint存储目录")
    checkpoint_on_failure: bool = Field(default=True, description="失败时是否保存Checkpoint")
    checkpoint_on_success: bool = Field(default=False, description="成功时是否保存Checkpoint")
    resume_from_latest: bool = Field(default=True, description="是否从最新的Checkpoint恢复")

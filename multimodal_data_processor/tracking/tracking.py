"""
数据处理追踪模型，用于记录操作对数据集的影响
"""
from datetime import datetime
from enum import Enum
from typing import List, Dict, Any, Optional, Union

from pydantic import BaseModel, Field



class OperationType(Enum):
    """操作类型枚举"""
    LOADING = "loading"
    FILTERING = "filtering"
    CLEANING = "cleaning"
    AUGMENTATION = "augmentation"
    DEDUPLICATION = "deduplication"
    FORMATTING = "formatting"
    GENERATION = "generation"
    AGGREGATION = "aggregation"
    GROUPING = "grouping"
    MAPPING = "mapping"
    SELECTION = "selection"
    SAVING = "saving"
    UTILITY = "utility"


class ChangeType(Enum):
    """变更类型枚举"""
    ROW_ADDED = "row_added"
    ROW_REMOVED = "row_removed"
    ROW_MODIFIED = "row_modified"
    COLUMN_ADDED = "column_added"
    COLUMN_REMOVED = "column_removed"
    COLUMN_MODIFIED = "column_modified"
    DUPLICATE_FOUND = "duplicate_found"
    DUPLICATE_REMOVED = "duplicate_removed"


class DataChangeRecord(BaseModel):
    """数据变更记录"""
    change_type: ChangeType = Field(..., description="变更类型")
    timestamp: datetime = Field(default_factory=datetime.now, description="变更时间戳")
    record_ids: Optional[List[Union[str, int]]] = Field(default=None, description="受影响的记录ID列表")
    columns_affected: Optional[List[str]] = Field(default=None, description="受影响的列")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="附加元数据")
    count: int = Field(default=0, description="变更的数量")


class OperationTrackingInfo(BaseModel):
    """操作追踪信息"""
    operation_id: str = Field(..., description="操作唯一标识符")
    operation_name: str = Field(..., description="操作名称")
    operation_type: OperationType = Field(..., description="操作类型")
    start_time: datetime = Field(default_factory=datetime.now, description="开始时间")
    end_time: Optional[datetime] = Field(default=None, description="结束时间")
    input_stats: Optional[Dict[str, Any]] = Field(default=None, description="输入数据统计")
    output_stats: Optional[Dict[str, Any]] = Field(default=None, description="输出数据统计")
    changes: List[DataChangeRecord] = Field(default=[], description="数据变更记录")
    parameters: Optional[Dict[str, Any]] = Field(default=None, description="操作参数")
    success: bool = Field(default=True, description="操作是否成功")
    error_message: Optional[str] = Field(default=None, description="错误消息")
    
    def finish_tracking(self, success: bool = True, error_message: Optional[str] = None):
        """标记操作完成"""
        self.end_time = datetime.now()
        self.success = success
        if error_message:
            self.error_message = error_message


class TrackingMetadata(BaseModel):
    """追踪元数据"""
    pipeline_id: str = Field(..., description="流水线ID")
    session_id: str = Field(..., description="会话ID")
    operations: List[OperationTrackingInfo] = Field(default=[], description="操作追踪信息列表")
    total_input_records: int = Field(default=0, description="总输入记录数")
    total_output_records: int = Field(default=0, description="总输出记录数")
    
    def add_operation(self, operation_info: OperationTrackingInfo):
        """添加操作追踪信息"""
        self.operations.append(operation_info)
        
        # 更新总计数
        if operation_info.output_stats and 'num_rows' in operation_info.output_stats:
            self.total_output_records = operation_info.output_stats['num_rows']
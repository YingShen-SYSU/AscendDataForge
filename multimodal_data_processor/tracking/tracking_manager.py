"""
追踪管理器 - 独立的追踪工具类，用于处理操作追踪逻辑
"""
from typing import Optional

from .data_tracker import DataTracker
from .tracking import OperationType
from ..core.dataset import MultimodalDataset


class _NullTracker:
    """空对象实现：当追踪功能被禁用时充当 DataTracker 的占位符。

    所有方法均为无操作，消除调用方的 None 判断。
    """

    def track_operation(self, *args, **kwargs) -> None:
        pass

    def get_tracking_metadata(self):
        return None


class TrackingManager:
    """追踪管理器，封装追踪器的相关操作。

    当 tracker=None 时自动使用 _NullTracker，调用方无需判断追踪器是否启用。
    """

    def __init__(self, tracker: Optional[DataTracker] = None):
        self.tracker = tracker if tracker is not None else _NullTracker()

    def track_operation(
        self,
        operation,
        input_dataset: Optional[MultimodalDataset],
        output_dataset: Optional[MultimodalDataset],
    ) -> None:
        """追踪操作执行前后的数据变化。"""
        self.tracker.track_operation(
            operation_name=operation.name,
            operation_type=operation.operation_type,
            input_dataset=input_dataset,
            output_dataset=output_dataset,
            parameters=operation.get_params(),
        )

    def get_tracking_report(self):
        """获取追踪报告；追踪未启用时返回 None。"""
        return self.tracker.get_tracking_metadata()

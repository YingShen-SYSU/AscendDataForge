"""
测试模块 - DataTracker类测试
"""
import pytest

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    ray = None
    HAS_RAY = False
    pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")

from multimodal_data_processor.tracking.data_tracker import DataTracker
from multimodal_data_processor.tracking.tracking import (
    OperationType,
    ChangeType,
    DataChangeRecord
)


class TestDataTrackerInit:
    """测试DataTracker初始化"""

    def test_init(self):
        """测试初始化"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        assert tracker.pipeline_id == "pipeline_001"
        assert tracker.session_id == "session_001"
        assert tracker.tracking_metadata is not None


class TestDataTrackerMethods:
    """测试DataTracker方法"""

    def test_start_operation_tracking(self):
        """测试开始操作追踪"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        tracker.start_operation_tracking(
            operation_name="text_loading",
            operation_type=OperationType.LOADING,
            parameters={"data_paths": ["data.json"]}
        )
        
        assert tracker.current_operation_info is not None
        assert tracker.current_operation_info.operation_name == "text_loading"

    def test_track_operation(self):
        """测试追踪操作"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        input_ds = ray.data.from_items([{"id": 1}, {"id": 2}])
        output_ds = ray.data.from_items([{"id": 1}, {"id": 2}, {"id": 3}])
        
        info = tracker.track_operation(
            operation_name="data_expansion",
            operation_type=OperationType.GENERATION,
            input_dataset=input_ds,
            output_dataset=output_ds
        )
        
        assert info is not None
        assert info.operation_name == "data_expansion"

    def test_track_operation_with_changes(self):
        """测试带显式变更记录的追踪"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        input_ds = ray.data.from_items([{"id": 1}])
        output_ds = ray.data.from_items([{"id": 1}, {"id": 2}])
        
        changes = [
            DataChangeRecord(change_type=ChangeType.ROW_ADDED, count=1)
        ]
        
        info = tracker.track_operation(
            operation_name="filter",
            operation_type=OperationType.FILTERING,
            input_dataset=input_ds,
            output_dataset=output_ds,
            changes=changes
        )
        
        assert len(info.changes) == 1

    def test_calculate_changes_row_added(self):
        """测试计算行增加变更"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        input_ds = ray.data.from_items([{"id": 1}])
        output_ds = ray.data.from_items([{"id": 1}, {"id": 2}, {"id": 3}])
        
        changes = tracker._calculate_changes(input_ds, output_ds)
        
        assert any(c.change_type == ChangeType.ROW_ADDED for c in changes)

    def test_calculate_changes_row_removed(self):
        """测试计算行删除变更"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        input_ds = ray.data.from_items([{"id": 1}, {"id": 2}, {"id": 3}])
        output_ds = ray.data.from_items([{"id": 1}])
        
        changes = tracker._calculate_changes(input_ds, output_ds)
        
        assert any(c.change_type == ChangeType.ROW_REMOVED for c in changes)

    def test_get_tracking_metadata(self):
        """测试获取追踪元数据"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        metadata = tracker.get_tracking_metadata()
        
        assert metadata.pipeline_id == "pipeline_001"

    def test_reset(self):
        """测试重置追踪器"""
        tracker = DataTracker("pipeline_001", "session_001")
        
        input_ds = ray.data.from_items([{"id": 1}])
        tracker.track_operation("test", OperationType.UTILITY, input_ds, input_ds)
        
        tracker.reset()
        
        assert len(tracker.tracking_metadata.operations) == 0

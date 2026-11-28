"""
数据追踪器 - 独立的追踪工具类，用于记录算子处理前后的数据变化
"""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from uuid import uuid4

from .tracking import (
    OperationType, ChangeType, DataChangeRecord,
    OperationTrackingInfo, TrackingMetadata
)


@dataclass
class _DatasetSnapshot:
    """一次性采集数据集的关键统计信息，避免重复访问。

    支持惰性采样模式（is_estimated=True）：优先从 Ray metadata / stats 估算行数，
    避免每步 count() 强制物化 Ray 执行计划。
    """
    row_count: int
    schema: Any
    column_names: List[str]
    sample_keys: List[str] = field(default_factory=list)
    # 新增：标记是否为全量计算（True=从 count() 实测，False=从 metadata 估算）
    is_estimated: bool = False

    @classmethod
    def take(cls, dataset, *, force: bool = False) -> Optional["_DatasetSnapshot"]:
        """从 dataset 采集快照。

        Args:
            dataset: MultimodalDataset 或 Ray Dataset
            force: True = 强制 count()+take(1)（破坏惰性求值，仅调试用）；
                   False = 优先采样估算（推荐，默认）
        """
        if dataset is None:
            return None
        try:
            # ── 方案A：强制全量物化（force=True）──────────────────────────
            if force:
                count = dataset.count()
                schema = dataset.schema()
                column_names = list(schema.names) if hasattr(schema, "names") else []
                sample_keys = []
                if count > 0:
                    row = dataset.take(1)[0]
                    sample_keys = list(row.keys()) if hasattr(row, "keys") else []
                return cls(
                    row_count=count,
                    schema=schema,
                    column_names=column_names,
                    sample_keys=sample_keys,
                    is_estimated=False,
                )

            # ── 方案B：从 Ray Dataset metadata 估算（推荐）────────────────
            try:
                metadata = dataset._get_metadata()
                if metadata:
                    est_rows = getattr(metadata, "num_rows", None)
                    if est_rows and est_rows > 0:
                        schema = dataset.schema()
                        column_names = list(schema.names) if hasattr(schema, "names") else []
                        return cls(
                            row_count=est_rows,
                            schema=schema,
                            column_names=column_names,
                            is_estimated=True,
                        )
            except Exception:
                pass

            # ── 方案C：从 Ray stats 提取估算值 ───────────────────────────
            try:
                stats = dataset.stats()
                if stats and stats.get("dataset_metrics"):
                    est_rows = stats["dataset_metrics"].get("num_rows_estimated", 0)
                    if est_rows > 0:
                        schema = dataset.schema()
                        column_names = list(schema.names) if hasattr(schema, "names") else []
                        return cls(
                            row_count=est_rows,
                            schema=schema,
                            column_names=column_names,
                            is_estimated=True,
                        )
            except Exception:
                pass

            # ── 兜底：强制全量（仅无法估算时）────────────────────────────
            return cls.take(dataset, force=True)

        except Exception as e:
            return cls(row_count=-1, schema=None, column_names=[], sample_keys=[])


class DataTracker:
    """数据追踪器 - 独立的追踪工具类。"""

    def __init__(self, pipeline_id: str, session_id: str, force_full_snapshot: bool = False):
        self.pipeline_id = pipeline_id
        self.session_id = session_id
        self._force_full_snapshot = force_full_snapshot
        self.tracking_metadata = TrackingMetadata(
            pipeline_id=pipeline_id,
            session_id=session_id,
        )
        self.current_operation_info: Optional[OperationTrackingInfo] = None

    # ── 公共接口 ──────────────────────────────────────────────────────────────

    def start_operation_tracking(
        self,
        operation_name: str,
        operation_type: OperationType,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """开始追踪一个操作。"""
        self.current_operation_info = OperationTrackingInfo(
            operation_id=str(uuid4()),
            operation_name=operation_name,
            operation_type=operation_type,
            parameters=parameters or {},
        )

    def track_operation(
        self,
        operation_name: str,
        operation_type: OperationType,
        input_dataset,
        output_dataset,
        parameters: Optional[Dict[str, Any]] = None,
        changes: Optional[List[DataChangeRecord]] = None,
    ) -> OperationTrackingInfo:
        """追踪操作对数据集的影响，返回操作追踪信息。"""
        input_snap = _DatasetSnapshot.take(input_dataset, force=self._force_full_snapshot)
        output_snap = _DatasetSnapshot.take(output_dataset, force=self._force_full_snapshot)

        operation_info = OperationTrackingInfo(
            operation_id=str(uuid4()),
            operation_name=operation_name,
            operation_type=operation_type,
            input_stats=self._snapshot_to_stats(input_snap),
            output_stats=self._snapshot_to_stats(output_snap),
            changes=changes or self._calculate_changes(input_snap, output_snap),
            parameters=parameters or {},
            success=True,
        )
        operation_info.finish_tracking()
        self.tracking_metadata.add_operation(operation_info)
        return operation_info

    def get_tracking_metadata(self) -> TrackingMetadata:
        """获取追踪元数据。"""
        return self.tracking_metadata

    def reset(self) -> None:
        """重置追踪器。"""
        self.tracking_metadata = TrackingMetadata(
            pipeline_id=self.pipeline_id,
            session_id=self.session_id,
        )
        self.current_operation_info = None

    # ── 内部变更检测 ──────────────────────────────────────────────────────────

    @staticmethod
    def _snapshot_to_stats(snap: Optional["_DatasetSnapshot"]) -> Dict[str, Any]:
        """将快照转为统计字典。"""
        if snap is None:
            return {}
        return {
            "num_rows": snap.row_count,
            "schema": str(snap.schema),
            "sample_keys": snap.sample_keys,
        }

    def _calculate_changes(
        self,
        input_snap: Optional["_DatasetSnapshot"],
        output_snap: Optional["_DatasetSnapshot"],
    ) -> List[DataChangeRecord]:
        """汇总行数变更与 schema 变更，对每类变更独立捕获异常。"""
        # 如果传入的是 Ray Dataset 而不是 _DatasetSnapshot，先转为快照
        if not isinstance(input_snap, _DatasetSnapshot):
            input_snap = _DatasetSnapshot.take(input_snap)
        if not isinstance(output_snap, _DatasetSnapshot):
            output_snap = _DatasetSnapshot.take(output_snap)

        if input_snap is None or output_snap is None:
            return []

        changes: List[DataChangeRecord] = []

        try:
            changes.extend(self._detect_row_changes(input_snap.row_count, output_snap.row_count))
        except Exception as e:
            changes.append(DataChangeRecord(
                change_type=ChangeType.ROW_MODIFIED,
                count=0,
                metadata={"error_calculating_row_changes": str(e)},
            ))

        try:
            changes.extend(self._detect_schema_changes(input_snap.schema, output_snap.schema))
        except Exception as e:
            changes.append(DataChangeRecord(
                change_type=ChangeType.ROW_MODIFIED,
                count=0,
                metadata={"error_calculating_schema_changes": str(e)},
            ))

        return changes

    @staticmethod
    def _detect_row_changes(input_count: int, output_count: int) -> List[DataChangeRecord]:
        """根据行数差生成 ROW_REMOVED / ROW_ADDED 记录。"""
        # 如果 snapshot 采集失败（row_count=-1），跳过行数变化检测
        if input_count < 0 or output_count < 0:
            return []
        diff = output_count - input_count
        if diff == 0:
            return []
        change_type = ChangeType.ROW_REMOVED if diff < 0 else ChangeType.ROW_ADDED
        return [DataChangeRecord(
            change_type=change_type,
            count=abs(diff),
            metadata={"reason": "operation_removed_rows" if diff < 0 else "operation_added_rows"},
        )]

    @staticmethod
    def _detect_schema_changes(input_schema, output_schema) -> List[DataChangeRecord]:
        """比较两个 schema 的列名差异，生成 COLUMN_ADDED / COLUMN_REMOVED 记录。"""
        if not (hasattr(input_schema, "names") and hasattr(output_schema, "names")):
            return []

        input_cols = set(input_schema.names)
        output_cols = set(output_schema.names)
        changes: List[DataChangeRecord] = []

        added = output_cols - input_cols
        if added:
            changes.append(DataChangeRecord(
                change_type=ChangeType.COLUMN_ADDED,
                count=len(added),
                columns_affected=list(added),
                metadata={"reason": "operation_added_columns"},
            ))

        removed = input_cols - output_cols
        if removed:
            changes.append(DataChangeRecord(
                change_type=ChangeType.COLUMN_REMOVED,
                count=len(removed),
                columns_affected=list(removed),
                metadata={"reason": "operation_removed_columns"},
            ))

        return changes

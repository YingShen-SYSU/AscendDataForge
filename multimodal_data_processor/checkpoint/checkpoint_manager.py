"""
Checkpoint管理器，负责保存和恢复数据处理流水线的状态
"""
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

import logging

logger = logging.getLogger(__name__)

from .checkpoint_models import (
    CheckpointMetadata, OperationState, CheckpointStatus,
    CheckpointType, CheckpointConfig
)


class CheckpointManager:
    """Checkpoint管理器，负责保存和恢复流水线状态。

    职责划分：
      - 磁盘 I/O：_load_metadata_file / _save_metadata_file / delete_checkpoint
      - 元数据规范化：_normalize_checkpoint_dict（兼容旧格式）
      - 生命周期管理：list_checkpoints / get_latest_checkpoint / _cleanup_old_checkpoints
      - 高层编排：save_checkpoint / load_checkpoint / restore_pipeline_from_checkpoint
    """

    def __init__(self, config: CheckpointConfig = None):
        self.config = config or CheckpointConfig()
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ── 磁盘 I/O ──────────────────────────────────────────────────────────────

    def _load_metadata_file(self, checkpoint_dir: Path) -> Optional[CheckpointMetadata]:
        """从目录中加载并反序列化 metadata.json，失败时返回 None。"""
        metadata_file = checkpoint_dir / "metadata.json"
        if not metadata_file.exists():
            return None
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            raw = self._normalize_checkpoint_dict(raw)
            return CheckpointMetadata(**raw)
        except Exception as e:
            logger.error("Error loading checkpoint from %s: %s", checkpoint_dir, e)
            return None

    @staticmethod
    def _normalize_checkpoint_dict(d: dict) -> dict:
        """将旧格式 'ClassName.MEMBER' 的 enum 字段规范化为纯字符串值。

        仅处理历史遗留的序列化格式，新写入的文件不需要此处理。
        """
        enum_fields = {
            "status": CheckpointStatus,
            "checkpoint_type": CheckpointType,
        }
        for field, enum_cls in enum_fields.items():
            raw = d.get(field)
            if isinstance(raw, str) and "." in raw:
                name = raw.rsplit(".", 1)[-1]  # 'ACTIVE' from 'CheckpointStatus.ACTIVE'
                try:
                    d[field] = enum_cls[name].value
                except KeyError:
                    pass  # 保留原值，由 Pydantic 在后续给出清晰报错
        return d

    def delete_checkpoint(self, checkpoint_path: str) -> None:
        """删除 Checkpoint 目录。"""
        path = Path(checkpoint_path)
        if path.exists():
            shutil.rmtree(path)

    # ── 生命周期管理 ──────────────────────────────────────────────────────────

    def list_checkpoints(self, pipeline_id: str = None) -> List[CheckpointMetadata]:
        """列出可用的 Checkpoints，按创建时间降序排列。"""
        checkpoints = []
        for subdir in self.checkpoint_dir.iterdir():
            if not subdir.is_dir():
                continue
            if pipeline_id and not subdir.name.startswith(pipeline_id):
                continue
            metadata = self._load_metadata_file(subdir)
            if metadata is not None:
                checkpoints.append(metadata)
        checkpoints.sort(key=lambda x: x.created_at, reverse=True)
        return checkpoints

    def get_latest_checkpoint(self, pipeline_id: str) -> Optional[CheckpointMetadata]:
        """获取最新的 Checkpoint，不存在时返回 None。"""
        checkpoints = self.list_checkpoints(pipeline_id)
        return checkpoints[0] if checkpoints else None

    def _cleanup_old_checkpoints(self, pipeline_id: str) -> None:
        """保留最新的 N 个 checkpoint，删除更旧的。"""
        checkpoints = self.list_checkpoints(pipeline_id)
        for old in checkpoints[self.config.max_checkpoints_to_keep:]:
            try:
                self.delete_checkpoint(old.storage_path)
                logger.info("Deleted old checkpoint: %s", old.checkpoint_id)
            except Exception as e:
                logger.error("Failed to delete checkpoint %s: %s", old.checkpoint_id, e)

    # ── 高层编排 ──────────────────────────────────────────────────────────────

    def save_checkpoint(
        self,
        pipeline_id: str,
        session_id: str,
        current_operation_index: int,
        completed_operations: List[OperationState],
        remaining_operations: List[Dict[str, Any]],
        dataset=None,
        data_location: Optional[str] = None,
    ) -> CheckpointMetadata:
        """保存 Checkpoint，返回写入的元数据对象。"""
        checkpoint_subdir = self.checkpoint_dir / (
            f"{pipeline_id}_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        checkpoint_subdir.mkdir(exist_ok=True)

        if dataset is not None:
            data_location = self._save_dataset_metadata(checkpoint_subdir, dataset, data_location)

        checkpoint_metadata = CheckpointMetadata(
            pipeline_id=pipeline_id,
            session_id=session_id,
            checkpoint_type=CheckpointType.OPERATION_LEVEL,
            current_operation_index=current_operation_index,  # ignored（computed_field）
            completed_operations=completed_operations,
            remaining_operations=remaining_operations,
            data_location=data_location,
            storage_path=str(checkpoint_subdir),
            total_operations=len(completed_operations) + len(remaining_operations),
        )

        metadata_file = checkpoint_subdir / "metadata.json"
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(
                checkpoint_metadata.model_dump(mode="json"),
                f, indent=2, ensure_ascii=False, default=str,
            )

        self._cleanup_old_checkpoints(pipeline_id)
        return checkpoint_metadata

    @staticmethod
    def _save_dataset_metadata(
        checkpoint_subdir: Path, dataset, data_location: Optional[str]
    ) -> str:
        """将数据集元信息持久化到 dataset.pkl，返回文件路径字符串。"""
        raw_ds = getattr(dataset, "dataset", dataset)
        dataset_metadata = {
            "count": raw_ds.count(),
            "schema": str(raw_ds.schema()),
            "path": data_location,
        }
        data_file = checkpoint_subdir / "dataset.pkl"
        with open(data_file, "wb") as f:
            pickle.dump(dataset_metadata, f)
        return str(data_file)

    def load_checkpoint(self, checkpoint_path: str) -> CheckpointMetadata:
        """加载指定路径的 Checkpoint 元数据。"""
        metadata = self._load_metadata_file(Path(checkpoint_path))
        if metadata is None:
            raise FileNotFoundError(
                f"Checkpoint metadata not found: {checkpoint_path}/metadata.json"
            )
        return metadata

    def load_dataset_from_checkpoint(self, checkpoint_path: str):
        """从 Checkpoint 加载数据集。

        当前实现只记录元信息日志并返回 None。
        若需恢复实际数据集，请在子类中覆盖此方法，从外部存储按
        dataset_metadata['path'] 重新加载数据。
        """
        data_file = Path(checkpoint_path) / "dataset.pkl"
        if not data_file.exists():
            return None
        with open(data_file, "rb") as f:
            dataset_metadata = pickle.load(f)
        logger.info("Dataset metadata loaded from checkpoint: %s", dataset_metadata)
        return None

    def restore_pipeline_from_checkpoint(self, checkpoint: CheckpointMetadata) -> tuple:
        """从 Checkpoint 恢复流水线，返回 (dataset, start_index, remaining_ops)。"""
        dataset = self.load_dataset_from_checkpoint(checkpoint.storage_path)
        return dataset, checkpoint.current_operation_index, checkpoint.remaining_operations

    # ── 工厂方法 ──────────────────────────────────────────────────────────────

    @staticmethod
    def create_operation_state(
        operation_id: str,
        operation_name: str,
        operation_type: str,
        parameters: Dict[str, Any] = None,
        status: str = "completed",
        metadata: Dict[str, Any] = None,
    ) -> OperationState:
        """创建操作状态对象（供 CheckpointManagerWrapper 调用）。"""
        return OperationState(
            operation_id=operation_id,
            operation_name=operation_name,
            operation_type=operation_type,
            end_time=datetime.now(),
            status=status,
            parameters=parameters,
            metadata=metadata,
        )



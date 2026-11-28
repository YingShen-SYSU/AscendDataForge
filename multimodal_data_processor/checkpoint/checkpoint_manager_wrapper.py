"""
检查点管理器包装类 - 封装检查点管理逻辑
"""
import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

from .checkpoint_manager import CheckpointManager
from .checkpoint_models import CheckpointConfig, CheckpointStatus, OperationState


class CheckpointManagerWrapper:
    """检查点管理器包装类，封装流水线执行中的检查点策略。"""

    def __init__(self, checkpoint_config: CheckpointConfig, pipeline_id: str, session_id: str):
        self.checkpoint_config = checkpoint_config
        self.pipeline_id = pipeline_id
        self.session_id = session_id
        self.checkpoint_manager: Optional[CheckpointManager] = (
            CheckpointManager(checkpoint_config) if checkpoint_config.enabled else None
        )

    # ── 构建操作状态的公共辅助方法 ─────────────────────────────────────────────

    def _build_completed_op_states(
        self, operations: List, indices: List[int], status: str = "completed"
    ) -> List[OperationState]:
        """根据索引列表构建已完成的操作状态列表。"""
        return [
            self.checkpoint_manager.create_operation_state(
                operation_id=str(j),
                operation_name=operations[j].name,
                operation_type=operations[j].operation_type.value,
                parameters=operations[j].get_params(),
                status=status,
            )
            for j in indices
            if j < len(operations)
        ]

    @staticmethod
    def _build_remaining_ops(operations: List, indices: List[int]) -> List[Dict[str, Any]]:
        """根据索引列表构建剩余操作的配置字典列表。"""
        return [
            {"name": operations[j].name, "params": operations[j].get_params()}
            for j in indices
            if j < len(operations)
        ]

    # ── 恢复 ──────────────────────────────────────────────────────────────────

    def should_resume_from_checkpoint(self, resume_from_checkpoint: Optional[bool]) -> tuple:
        """检查是否应该从检查点恢复，返回 (should_resume, dataset, start_index, ops)。"""
        if not self.checkpoint_manager:
            return False, None, 0, []

        should_check = resume_from_checkpoint or (
            resume_from_checkpoint is None and self.checkpoint_config.resume_from_latest
        )
        if not should_check:
            return False, None, 0, []

        latest = self.checkpoint_manager.get_latest_checkpoint(self.pipeline_id)
        if latest and latest.status == CheckpointStatus.ACTIVE:
            logger.info("Resuming from checkpoint: %s", latest.checkpoint_id)
            dataset, start_index, remaining_ops = (
                self.checkpoint_manager.restore_pipeline_from_checkpoint(latest)
            )
            return True, dataset, start_index, remaining_ops

        return False, None, 0, []

    # ── 保存（三种场景共享构建逻辑） ──────────────────────────────────────────

    def save_checkpoint_if_needed(
        self,
        operations: List,
        current_operation_idx: int,
        processed_dataset,
        completed_ops_indices: List[int],
        remaining_ops_indices: List[int],
    ) -> None:
        """根据配置的间隔决定是否保存周期性检查点。"""
        if not self.checkpoint_manager:
            return
        if (current_operation_idx + 1) % self.checkpoint_config.auto_save_interval_ops != 0:
            return

        self.checkpoint_manager.save_checkpoint(
            pipeline_id=self.pipeline_id,
            session_id=self.session_id,
            current_operation_index=current_operation_idx,
            completed_operations=self._build_completed_op_states(operations, completed_ops_indices),
            remaining_operations=self._build_remaining_ops(operations, remaining_ops_indices),
            dataset=processed_dataset,
        )
        logger.info("Checkpoint saved after operation %s", current_operation_idx + 1)

    def save_checkpoint_on_failure(
        self,
        operations: List,
        operation_idx: int,
        processed_dataset,
        error: Exception,
    ) -> None:
        """在操作失败时保存包含失败信息的检查点。"""
        if not self.checkpoint_manager or not self.checkpoint_config.checkpoint_on_failure:
            return

        completed_ops = self._build_completed_op_states(
            operations, list(range(operation_idx))
        )
        failed_op = self.checkpoint_manager.create_operation_state(
            operation_id=str(operation_idx),
            operation_name=operations[operation_idx].name,
            operation_type=operations[operation_idx].operation_type.value,
            parameters=operations[operation_idx].get_params(),
            status="failed",
            metadata={"error": str(error)},
        )
        completed_ops.append(failed_op)

        self.checkpoint_manager.save_checkpoint(
            pipeline_id=self.pipeline_id,
            session_id=self.session_id,
            current_operation_index=operation_idx,
            completed_operations=completed_ops,
            remaining_operations=self._build_remaining_ops(
                operations, list(range(operation_idx + 1, len(operations)))
            ),
            dataset=processed_dataset,
        )
        logger.info("Checkpoint saved after failure at operation %s", operation_idx + 1)

    def save_final_checkpoint(self, operations: List, processed_dataset) -> None:
        """在流水线成功完成时保存最终检查点。"""
        if not self.checkpoint_manager or not self.checkpoint_config.checkpoint_on_success:
            return

        self.checkpoint_manager.save_checkpoint(
            pipeline_id=self.pipeline_id,
            session_id=self.session_id,
            current_operation_index=len(operations),
            completed_operations=self._build_completed_op_states(
                operations, list(range(len(operations)))
            ),
            remaining_operations=[],
            dataset=processed_dataset,
        )

    def save_manual_checkpoint(self, checkpoint_name: Optional[str] = None) -> None:
        """手动触发检查点保存。

        注意：此方法只能保存空状态（无执行进度）。若需在流水线执行过程中手动
        保存，请在 pipeline.run() 内部的回调中调用 save_checkpoint_if_needed()。
        """
        if not self.checkpoint_manager:
            logger.debug("Checkpoint manager is not enabled")
            return

        checkpoint_metadata = self.checkpoint_manager.save_checkpoint(
            pipeline_id=self.pipeline_id,
            session_id=self.session_id,
            current_operation_index=0,
            completed_operations=[],
            remaining_operations=[],
            dataset=None,
        )
        logger.info("Manual checkpoint saved: %s", checkpoint_metadata.checkpoint_id)

    # ── 查询 ──────────────────────────────────────────────────────────────────

    def list_checkpoints(self) -> List:
        """列出当前 pipeline 的所有可用检查点。"""
        if not self.checkpoint_manager:
            logger.debug("Checkpoint manager is not enabled")
            return []
        return self.checkpoint_manager.list_checkpoints(self.pipeline_id)

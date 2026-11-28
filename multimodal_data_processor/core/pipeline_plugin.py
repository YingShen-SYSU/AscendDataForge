"""
Pipeline 插件接口定义与参考实现。

所有扩展能力（Tracking、Checkpoint、Quality、Experiment、AdaptiveScheduling）
均实现 PipelinePlugin 接口，由 MultimodalPipeline 统一调度。
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, TYPE_CHECKING
import logging

if TYPE_CHECKING:
    from .dataset import MultimodalDataset
    from .operation import Operation
    from .pipeline import MultimodalPipeline

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 插件接口
# ─────────────────────────────────────────────────────────────────────────────

class PipelinePlugin(ABC):
    """Pipeline 生命周期插件接口。"""

    # 子类必须设置
    name: str = "base_plugin"

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        """Pipeline.__init__ 完成后调用。"""
        pass

    def before_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
    ) -> None:
        """单个操作执行前调用。"""
        pass

    def after_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
        output_ds: "MultimodalDataset",
        duration_sec: float,
    ) -> None:
        """单个操作执行后调用。"""
        pass

    def on_pipeline_complete(
        self, pipeline: "MultimodalPipeline", final_dataset: "MultimodalDataset"
    ) -> None:
        """流水线成功完成时调用。"""
        pass

    def on_pipeline_failure(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        exception: Exception,
    ) -> None:
        """流水线执行失败时调用。"""
        pass

    def before_pipeline(self, pipeline: "MultimodalPipeline") -> None:
        """Pipeline.run() 开始前调用。"""
        pass

    def after_dag_node(
        self,
        pipeline: "MultimodalPipeline",
        node_id: str,
        output: "MultimodalDataset",
    ) -> None:
        """DAG 节点执行完成后调用。"""
        pass


# ─────────────────────────────────────────────────────────────────────────────
# 1. TrackingPlugin — 封装 DataTracker + TrackingManager
# ─────────────────────────────────────────────────────────────────────────────

class TrackingPlugin(PipelinePlugin):
    """数据追踪插件。"""

    name = "data_tracking"

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        self._tracker = None
        self._manager = None

    # ── PipelinePlugin 接口 ──────────────────────────────────────────────────

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        if not self._enabled:
            self._manager = _NullTrackingManager()
            return

        from ..tracking.data_tracker import DataTracker
        from ..tracking.tracking_manager import TrackingManager

        # 从 GlobalConfig 读取 force_full_snapshot 配置
        force_full_snapshot = False
        if pipeline.config_model and pipeline.config_model.global_config:
            force_full_snapshot = pipeline.config_model.global_config.force_full_snapshot

        self._tracker = DataTracker(pipeline.pipeline_id, pipeline.session_id, force_full_snapshot)
        self._manager = TrackingManager(self._tracker)
        logger.info("TrackingPlugin initialized (enabled=True)")

    def after_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
        output_ds: "MultimodalDataset",
        duration_sec: float,
    ) -> None:
        self._manager.track_operation(
            operation=operation,
            input_dataset=input_ds,
            output_dataset=output_ds,
        )

    def get_tracker(self):
        """暴露 tracker 引用，供 Pipeline 获取追踪报告。"""
        return self._tracker

    def get_manager(self):
        return self._manager


class _NullTrackingManager:
    """追踪禁用时的空实现。"""

    def track_operation(self, *args, **kwargs) -> None:
        pass

    def get_tracking_report(self):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 2. CheckpointPlugin — 封装 CheckpointManagerWrapper
# ─────────────────────────────────────────────────────────────────────────────

class CheckpointPlugin(PipelinePlugin):
    """检查点插件。"""

    name = "checkpoint"

    def __init__(self, checkpoint_config=None, pipeline_id: str = None, session_id: str = None):
        self._checkpoint_config = checkpoint_config
        self._pipeline_id = pipeline_id
        self._session_id = session_id
        self._wrapper = None

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        from ..checkpoint.checkpoint_manager import CheckpointConfig
        from ..checkpoint.checkpoint_manager_wrapper import CheckpointManagerWrapper

        cfg = self._checkpoint_config or CheckpointConfig()
        self._wrapper = CheckpointManagerWrapper(
            cfg, pipeline.pipeline_id, pipeline.session_id
        )
        logger.info("CheckpointPlugin initialized")

    def after_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
        output_ds: "MultimodalDataset",
        duration_sec: float,
    ) -> None:
        if self._wrapper is None:
            return
        # 跳过 IO 算子的 Checkpoint（副作用不可重复）
        if getattr(operation, "IS_IO_OPERATION", False):
            return
        completed = list(range(op_index + 1))
        remaining = list(range(op_index + 1, len(pipeline.operations)))
        self._wrapper.save_checkpoint_if_needed(
            operations=pipeline.operations,
            current_operation_idx=op_index,
            processed_dataset=output_ds,
            completed_ops_indices=completed,
            remaining_ops_indices=remaining,
        )

    def get_wrapper(self):
        return self._wrapper


# ─────────────────────────────────────────────────────────────────────────────
# 3. QualityPlugin — 封装 DataQualityAssessor
# ─────────────────────────────────────────────────────────────────────────────

class QualityPlugin(PipelinePlugin):
    """数据质量评估插件。"""

    name = "quality_assessment"

    def __init__(self, quality_config=None):
        self._quality_config = quality_config
        self._assessor = None

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        if self._quality_config is None:
            return
        try:
            from ..quality.quality_assessor import DataQualityAssessor
            self._assessor = DataQualityAssessor(self._quality_config)
            logger.info("QualityPlugin initialized")
        except Exception as e:
            logger.warning("QualityPlugin init failed: %s", e)

    def after_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
        output_ds: "MultimodalDataset",
        duration_sec: float,
    ) -> None:
        if self._assessor is None:
            return
        try:
            self._assessor.assess(output_ds, operation.name)
        except Exception as e:
            logger.warning("Quality assessment failed for %s: %s", operation.name, e)

    def get_assessor(self):
        return self._assessor


# ─────────────────────────────────────────────────────────────────────────────
# 3b. OpsQualityPlugin — 封装 OpsQualityAssessor
# ─────────────────────────────────────────────────────────────────────────────

class OpsQualityPlugin(PipelinePlugin):
    """多模态算子产物质量评估插件。

    插件只记录评估结果，不修改后续 pipeline 的数据流。
    """

    name = "ops_quality_assessment"

    def __init__(
        self,
        quality_config=None,
        assess_after_operations: bool = True,
    ):
        self._quality_config = quality_config
        self._assess_after_operations = assess_after_operations
        self._assessor = None
        self._reports: List[Dict[str, Any]] = []

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        try:
            from ..quality.ops_quality_assessor import (
                OpsQualityAssessmentConfig,
                OpsQualityAssessor,
            )

            config = self._quality_config or OpsQualityAssessmentConfig()
            self._assessor = OpsQualityAssessor(config)
            logger.info("OpsQualityPlugin initialized")
        except Exception as e:
            logger.warning("OpsQualityPlugin init failed: %s", e)

    def after_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
        output_ds: "MultimodalDataset",
        duration_sec: float,
    ) -> None:
        if self._assessor is None or not self._assess_after_operations:
            return
        assessment_rows = self._build_after_operation_assessment_rows(
            input_ds=input_ds,
            output_ds=output_ds,
        )
        self._assess_snapshot(
            dataset=output_ds,
            rows=assessment_rows,
            stage="after_operation",
            operation_name=operation.name,
            op_index=op_index,
            duration_sec=duration_sec,
        )

    def _build_after_operation_assessment_rows(
        self,
        input_ds: "MultimodalDataset",
        output_ds: "MultimodalDataset",
    ) -> Optional[List[Dict[str, Any]]]:
        """Build temporary assessment rows without changing pipeline data."""
        if input_ds is None or output_ds is None or self._assessor is None:
            return None

        try:
            sample_size = max(0, int(self._assessor.config.sample_size))
            if sample_size == 0:
                return []

            before_rows = input_ds.dataset.limit(sample_size).take_all()
            after_rows = output_ds.dataset.limit(sample_size).take_all()
            pair_count = min(len(before_rows), len(after_rows))
            if pair_count == 0:
                return None

            rows = []
            for before_row, after_row in zip(
                before_rows[:pair_count],
                after_rows[:pair_count],
            ):
                row = dict(after_row)
                generated_text = self._generated_text_value(after_row)
                row.setdefault("generated_text", generated_text)
                row.setdefault("before_text", self._preferred_text_value(before_row))
                row.setdefault("after_text", self._preferred_text_value(after_row) or generated_text)
                rows.append(row)
            return rows
        except Exception as e:
            logger.warning("Failed to build ops quality assessment view: %s", e)
            return None

    @staticmethod
    def _preferred_text_value(row: Dict[str, Any]) -> Any:
        if row.get("output_text") is not None:
            return row.get("output_text")
        if row.get("after_text") is not None:
            return row.get("after_text")
        return row.get("text")

    @staticmethod
    def _generated_text_value(row: Dict[str, Any]) -> Any:
        for key in (
            "generated_text",
            "dense_caption_text",
            "caption",
            "dense_caption",
            "output_text",
            "text",
        ):
            value = row.get(key)
            if value not in (None, ""):
                return OpsQualityPlugin._textual_generated_value(value)
        triplets = row.get("qae_triplets")
        if isinstance(triplets, list):
            parts = []
            for triplet in triplets:
                if not isinstance(triplet, dict):
                    continue
                question = str(triplet.get("question") or "").strip()
                answer = str(triplet.get("answer") or "").strip()
                if question or answer:
                    parts.append(f"{question} {answer}".strip())
            if parts:
                return "\n".join(parts)
        return None

    @staticmethod
    def _textual_generated_value(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        for key in ("summary", "caption", "text", "dense_caption_text"):
            text = value.get(key)
            if isinstance(text, str) and text.strip():
                return text
        parts = []
        scene = value.get("scene")
        if isinstance(scene, dict):
            parts.extend(str(item).strip() for item in scene.values() if item)
        for list_key in ("objects", "relations", "actions", "text_in_image"):
            items = value.get(list_key)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict):
                    parts.extend(str(part).strip() for part in item.values() if part)
                elif item:
                    parts.append(str(item).strip())
        text = " ".join(part for part in parts if part).strip()
        return text or value

    def _assess_snapshot(
        self,
        dataset: "MultimodalDataset",
        rows: Optional[List[Dict[str, Any]]],
        stage: str,
        operation_name: Optional[str],
        op_index: Optional[int],
        duration_sec: Optional[float],
    ) -> None:
        try:
            if rows is None:
                result = self._assessor.evaluate(dataset)
            else:
                result = self._assessor.evaluate_rows(dataset, rows)
            report_items = result.to_report_items(
                related_operations=[operation_name] if operation_name else None,
            )
            self._reports.append(
                {
                    "stage": stage,
                    "operation_name": operation_name,
                    "op_index": op_index,
                    "duration_sec": duration_sec,
                    "result": result,
                    "report_items": report_items,
                }
            )
        except Exception as e:
            label = operation_name or stage
            logger.warning("Ops quality assessment failed for %s: %s", label, e)

    def get_assessor(self):
        return self._assessor

    def get_reports(self) -> List[Dict[str, Any]]:
        return list(self._reports)


# ─────────────────────────────────────────────────────────────────────────────
# 4. ExperimentPlugin — 封装 ExperimentTracker
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentPlugin(PipelinePlugin):
    """实验追踪插件。"""

    name = "experiment_tracking"

    def __init__(
        self,
        experiment_tracker=None,
        experiment_id: str = None,
        experiment_tags: Dict[str, str] = None,
        experiment_notes: str = "",
    ):
        self._tracker = experiment_tracker
        self._experiment_id = experiment_id
        self._experiment_tags = experiment_tags or {}
        self._experiment_notes = experiment_notes
        self._run_id: Optional[str] = None

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        if self._tracker is None or self._experiment_id is None:
            return
        logger.info("ExperimentPlugin initialized (experiment_id=%s)", self._experiment_id)

    def before_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
    ) -> None:
        if self._run_id is None and self._tracker is not None and self._experiment_id is not None:
            try:
                run = self._tracker.start_run(
                    experiment_id=self._experiment_id,
                    pipeline_config=pipeline.config,
                    tags=self._experiment_tags,
                    notes=self._experiment_notes,
                )
                self._run_id = run.run_id
            except Exception as e:
                logger.warning("Failed to start experiment run: %s", e)

    def on_pipeline_complete(
        self, pipeline: "MultimodalPipeline", final_dataset: "MultimodalDataset"
    ) -> None:
        self._complete_run(pipeline, failed=False)

    def on_pipeline_failure(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        exception: Exception,
    ) -> None:
        self._complete_run(pipeline, failed=True)

    def _complete_run(self, pipeline: "MultimodalPipeline", failed: bool) -> None:
        if self._tracker is None or self._run_id is None:
            return
        try:
            from ..experiments.experiment_models import RunStatus
            status = RunStatus.FAILED if failed else RunStatus.COMPLETED
            self._tracker.complete_run(
                run_id=self._run_id,
                experiment_id=self._experiment_id,
                status=status,
                tracking_report=None,
            )
        except Exception as e:
            logger.warning("Failed to complete experiment run: %s", e)


# ─────────────────────────────────────────────────────────────────────────────
# 5. AdaptiveSchedulingPlugin — 封装 AdaptiveResourceScheduler
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveSchedulingPlugin(PipelinePlugin):
    """自适应资源调度插件。"""

    name = "adaptive_scheduling"

    def __init__(self, history_db_path: str = None):
        self._history_db_path = history_db_path
        self._scheduler = None

    def on_pipeline_init(self, pipeline: "MultimodalPipeline") -> None:
        try:
            from .scheduler.adaptive_scheduler import AdaptiveResourceScheduler
            from .scheduler.resource_history import ResourceHistoryDB

            db = ResourceHistoryDB(self._history_db_path) if self._history_db_path else ResourceHistoryDB()
            self._scheduler = AdaptiveResourceScheduler(db)
            logger.info("AdaptiveSchedulingPlugin initialized")
        except Exception as e:
            logger.warning("AdaptiveSchedulingPlugin init failed: %s", e)

    def before_operation(
        self,
        pipeline: "MultimodalPipeline",
        operation: "Operation",
        op_index: int,
        input_ds: "MultimodalDataset",
    ) -> None:
        if self._scheduler is None:
            return
        try:
            resources = self._scheduler.recommend_resources(operation, input_ds)
            logger.info(
                "[AdaptiveScheduler] 推荐资源：CPU=%s, GPU=%s, batch_size=%s",
                resources.get("num_cpus"), resources.get("num_gpus"), resources.get("batch_size"),
            )
        except Exception as e:
            logger.warning("Resource recommendation failed: %s", e)

    def get_scheduler(self):
        return self._scheduler

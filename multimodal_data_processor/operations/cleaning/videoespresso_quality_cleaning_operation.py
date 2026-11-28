from __future__ import annotations

import copy
from typing import Any, Optional

from .cleaning_operator import CleaningOperation
from ...core.dataset import MultimodalDataset
from ..augmentation.videoespresso_quality_scoring_operation import (
    VideoEspressoQualityScoringOperation,
)
from ..augmentation.video_cot_evidence_annotation_operation import (
    VIDEOESPRESSO_HIGH_LEVEL_TASKS,
    VIDEOESPRESSO_TASK_REASONING_AXES,
    VIDEOESPRESSO_TASK_TAXONOMY,
    TASK_SUPPORT_LEVEL_RANK,
    canonicalize_videoespresso_task,
)


VIDEOESPRESSO_QUALITY_CLEANING_REPORT_SCHEMA_VERSION = (
    "videoespresso_quality_cleaning_report_v1"
)
DEFAULT_REJECT_ISSUE_CODES = ("shallow_question",)


class VideoEspressoQualityCleaningOperation(CleaningOperation):
    """Filter low-quality QA items from VideoEspresso compact Step 2/3 rows."""

    PARAMS_SCHEMA = {
        "category": "cleaning",
        "description": "Filter VideoEspresso compact QA items by quality issue codes.",
        "params": {
            "reject_issue_codes": {
                "type": "array",
                "required": False,
                "default": list(DEFAULT_REJECT_ISSUE_CODES),
            },
            "quality_scoring_params": {
                "type": "object",
                "required": False,
                "default": {},
            },
            "report_key": {
                "type": "string",
                "required": False,
                "default": "quality_cleaning",
            },
            "refill_params": {
                "type": "object",
                "required": False,
                "default": {},
            },
        },
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        super().__init__(params)
        reject_issue_codes = self.params.get("reject_issue_codes")
        if reject_issue_codes is None:
            reject_issue_codes = DEFAULT_REJECT_ISSUE_CODES
        if isinstance(reject_issue_codes, str):
            reject_issue_codes = [reject_issue_codes]
        self.reject_issue_codes = [
            str(issue).strip()
            for issue in reject_issue_codes
            if str(issue).strip()
        ]
        if not self.reject_issue_codes:
            raise ValueError("reject_issue_codes must contain at least one issue code.")
        quality_scoring_params = self.params.get("quality_scoring_params") or {}
        if not isinstance(quality_scoring_params, dict):
            raise ValueError("quality_scoring_params must be a dict.")
        self.quality_scoring_params = dict(quality_scoring_params)
        self.report_key = str(self.params.get("report_key") or "quality_cleaning")
        refill_params = self.params.get("refill_params") or {}
        if not isinstance(refill_params, dict):
            raise ValueError("refill_params must be a dict.")
        self.refill_params = dict(refill_params)

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return dataset.map(lambda row: self.clean(dict(row)))

    def clean(self, row: dict[str, Any]) -> dict[str, Any]:
        source = copy.deepcopy(row)
        qa_items = source.get("qa_items")
        if not isinstance(qa_items, list) or not qa_items:
            raise ValueError("VideoEspresso quality cleaning requires non-empty qa_items.")

        quality_report = VideoEspressoQualityScoringOperation(
            self.quality_scoring_params
        ).score(source)
        qa_quality = [
            item
            for item in quality_report.get("qa_quality") or []
            if isinstance(item, dict)
        ]
        multimodal_quality = [
            item
            for item in quality_report.get("multimodal_cot_quality") or []
            if isinstance(item, dict)
        ]
        multimodal_quality_by_qa_id = {
            str(item.get("qa_id") or ""): item
            for item in multimodal_quality
            if str(item.get("qa_id") or "")
        }
        reject_issue_set = set(self.reject_issue_codes)
        kept_items = []
        removed_items = []
        for index, qa_item in enumerate(qa_items):
            qa_report = qa_quality[index] if index < len(qa_quality) else {}
            qa_id = str(qa_item.get("id") or qa_report.get("qa_id") or "")
            multimodal_report = multimodal_quality_by_qa_id.get(qa_id)
            if multimodal_report is None and index < len(multimodal_quality):
                multimodal_report = multimodal_quality[index]
            issues = sorted(
                {
                    str(issue)
                    for report in (qa_report, multimodal_report or {})
                    for issue in report.get("issues") or []
                }
            )
            matched_reject_issues = sorted(reject_issue_set.intersection(issues))
            if matched_reject_issues:
                removed_items.append(
                    {
                        "id": qa_id,
                        "task": str(qa_item.get("task") or qa_report.get("task") or ""),
                        "reasoning_axis": str(
                            qa_item.get("reasoning_axis")
                            or qa_report.get("reasoning_axis")
                            or ""
                        ),
                        "question": str(qa_item.get("question") or ""),
                        "issues": issues,
                        "matched_reject_issue_codes": matched_reject_issues,
                    }
                )
            else:
                kept_items.append(qa_item)

        source["qa_items"] = kept_items
        source["counts"] = self._updated_counts(source.get("counts"), kept_items)
        report = {
            "schema_version": VIDEOESPRESSO_QUALITY_CLEANING_REPORT_SCHEMA_VERSION,
            "input_stage": quality_report.get("input_stage"),
            "reject_issue_codes": self.reject_issue_codes,
            "counts": {
                "qa_items_before": len(qa_items),
                "qa_items_after": len(kept_items),
                "qa_items_removed": len(removed_items),
            },
            "kept_qa_ids": [str(item.get("id") or "") for item in kept_items],
            "removed_qa_items": removed_items,
            "source_quality_summary": quality_report.get("summary") or {},
        }
        refill_plan = self._build_refill_plan(
            kept_items=kept_items,
            quality_summary=quality_report.get("summary") or {},
        )
        if refill_plan is not None:
            report["refill_plan"] = refill_plan
            report["counts"]["refill_items_requested"] = len(
                refill_plan.get("target_qa_items") or []
            )
        source[self.report_key] = report
        return source

    def _build_refill_plan(
        self,
        kept_items: list[dict[str, Any]],
        quality_summary: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not bool(self.refill_params.get("enabled", False)):
            return None
        min_task_diversity = int(
            self.refill_params.get(
                "min_task_diversity",
                self.quality_scoring_params.get("min_task_diversity", 3),
            )
        )
        min_axis_diversity = int(
            self.refill_params.get(
                "min_reasoning_axis_diversity",
                self.quality_scoring_params.get("min_reasoning_axis_diversity", 3),
            )
        )
        present_tasks = {
            canonicalize_videoespresso_task(item.get("task"))
            for item in kept_items
            if canonicalize_videoespresso_task(item.get("task"))
        }
        present_axes = {
            str(item.get("reasoning_axis") or "")
            for item in kept_items
            if str(item.get("reasoning_axis") or "")
        }
        missing_task_diversity = max(0, min_task_diversity - len(present_tasks))
        missing_axis_diversity = max(0, min_axis_diversity - len(present_axes))
        if missing_task_diversity == 0 and missing_axis_diversity == 0:
            return {
                "needed": False,
                "missing": {
                    "task_diversity": 0,
                    "reasoning_axis_diversity": 0,
                },
                "source_issue_counts": dict(
                    (quality_summary.get("issue_counts") or {})
                ),
                "target_qa_items": [],
            }
        max_refill_items = int(
            self.refill_params.get(
                "max_refill_items",
                max(missing_task_diversity, missing_axis_diversity),
            )
        )
        max_refill_items = max(0, max_refill_items)
        candidate_tasks = self._candidate_refill_tasks()
        target_items = []
        for task in candidate_tasks:
            if len(target_items) >= max_refill_items:
                break
            if task in present_tasks:
                continue
            axis = self._preferred_axis_for_task(task, present_axes)
            target_items.append(
                {
                    "task": task,
                    "reasoning_axis": axis,
                    "reason": "Fill post-clean task/reasoning-axis diversity gap.",
                }
            )
            present_tasks.add(task)
            if axis:
                present_axes.add(axis)
            if (
                len(present_tasks) >= min_task_diversity
                and len(present_axes) >= min_axis_diversity
            ):
                break
        return {
            "needed": bool(target_items),
            "missing": {
                "task_diversity": missing_task_diversity,
                "reasoning_axis_diversity": missing_axis_diversity,
            },
            "source_issue_counts": dict(
                (quality_summary.get("issue_counts") or {})
            ),
            "target_qa_items": target_items,
        }

    def _candidate_refill_tasks(self) -> list[str]:
        task_support = self.refill_params.get("task_support") or {}
        if not isinstance(task_support, dict):
            task_support = {}
        candidates = []
        ranked_items = []
        for key, source_rank in (
            ("high_level_task_candidates", 0),
            ("supported_tasks", 1),
        ):
            for index, item in enumerate(task_support.get(key) or []):
                if not isinstance(item, dict):
                    continue
                task = canonicalize_videoespresso_task(item.get("task"))
                if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                    continue
                support_rank = TASK_SUPPORT_LEVEL_RANK.get(
                    str(item.get("support_level") or "").lower(),
                    0,
                )
                high_level_rank = 0 if task in VIDEOESPRESSO_HIGH_LEVEL_TASKS else 1
                ranked_items.append(
                    (source_rank, high_level_rank, -support_rank, index, task)
                )
        for _source_rank, _high_level_rank, _support_rank, _index, task in sorted(ranked_items):
            if task not in candidates:
                candidates.append(task)
        for task in VIDEOESPRESSO_HIGH_LEVEL_TASKS:
            if task not in candidates:
                candidates.append(task)
        return candidates

    @staticmethod
    def _preferred_axis_for_task(task: str, present_axes: set[str]) -> str:
        allowed_axes = [
            axis
            for axis in (
                "situation_inference",
                "causal_cue",
                "contrast",
                "temporal_change",
                "role_state",
                "interaction",
            )
            if axis in VIDEOESPRESSO_TASK_REASONING_AXES.get(task, set())
        ]
        for axis in allowed_axes:
            if axis not in present_axes:
                return axis
        return allowed_axes[0] if allowed_axes else ""

    @staticmethod
    def _updated_counts(
        existing_counts: Any,
        qa_items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        counts = dict(existing_counts or {})
        counts["qa_items"] = len(qa_items)
        spatial_count = 0
        temporal_count = 0
        saw_multimodal_cot = False
        for qa_item in qa_items:
            multimodal_cot = qa_item.get("multimodal_cot")
            if not isinstance(multimodal_cot, dict):
                continue
            saw_multimodal_cot = True
            spatial_count += len(multimodal_cot.get("spatial_annotations") or [])
            temporal_count += len(multimodal_cot.get("temporal_annotations") or [])
        if saw_multimodal_cot or "spatial_annotations" in counts:
            counts["spatial_annotations"] = spatial_count
        if saw_multimodal_cot or "temporal_annotations" in counts:
            counts["temporal_annotations"] = temporal_count
        return counts

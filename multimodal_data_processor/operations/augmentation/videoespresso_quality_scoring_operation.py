from __future__ import annotations

import difflib
from collections import Counter
from typing import Any, Optional

from .video_augmentation_operator import VideoAugmentationOperation
from .video_cot_evidence_annotation_operation import (
    SHALLOW_QUESTION_PREFIXES,
    VIDEOESPRESSO_REASONING_AXES,
    VIDEOESPRESSO_TASK_TAXONOMY,
    canonicalize_videoespresso_task,
)
from .video_multimodal_cot_annotation_operation import ABSTRACT_KEY_ITEM_PHRASES
from .videoespresso_qa_generation_filtering_operation import (
    GLOBAL_REASONING_SCOPE,
    LOCAL_REASONING_SCOPE,
    VIDEOESPRESSO_REASONING_SCOPES,
)
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


VIDEOESPRESSO_QUALITY_REPORT_SCHEMA_VERSION = "videoespresso_quality_report_v1"


class VideoEspressoQualityScoringOperation(VideoAugmentationOperation):
    """Score VideoEspresso Step 2/3 compact artifacts without mutating them."""

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "独立评估 VideoEspresso Step 2/3 compact 数据质量",
        "params": {
            "input_stage": {
                "type": "string",
                "required": False,
                "default": "auto",
            },
            "caption_copy_threshold": {
                "type": "number",
                "required": False,
                "default": 0.86,
            },
            "clip_min_score": {
                "type": "number",
                "required": False,
                "default": 0.2,
            },
            "temporal_min_score": {
                "type": "number",
                "required": False,
                "default": 0.45,
            },
            "min_task_diversity": {
                "type": "integer",
                "required": False,
                "default": 3,
            },
            "min_reasoning_axis_diversity": {
                "type": "integer",
                "required": False,
                "default": 3,
            },
            "global_min_frames": {"type": "integer", "required": False, "default": 3},
            "global_min_reasoning_steps": {
                "type": "integer",
                "required": False,
                "default": 3,
            },
            "global_max_reasoning_steps": {
                "type": "integer",
                "required": False,
                "default": 5,
            },
            "global_min_answer_words": {
                "type": "integer",
                "required": False,
                "default": 45,
            },
            "global_max_answer_words": {
                "type": "integer",
                "required": False,
                "default": 160,
            },
        },
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        provided_params = dict(params or {})
        super().__init__(params)
        self.input_stage = str(self.params.get("input_stage") or "auto").lower()
        if self.input_stage not in {"auto", "step2", "step3"}:
            raise ValueError("input_stage must be one of: auto, step2, step3.")
        self.caption_copy_threshold = float(self.params.get("caption_copy_threshold", 0.86))
        self.clip_min_score = float(self.params.get("clip_min_score", 0.2))
        self.temporal_min_score = float(self.params.get("temporal_min_score", 0.45))
        self.min_task_diversity = int(self.params.get("min_task_diversity", 3))
        self.min_reasoning_axis_diversity = int(
            self.params.get("min_reasoning_axis_diversity", 3)
        )
        self.global_min_frames = int(self.params.get("global_min_frames", 3))
        self.global_min_reasoning_steps = int(
            self.params.get("global_min_reasoning_steps", 3)
        )
        self.global_max_reasoning_steps = int(
            self.params.get("global_max_reasoning_steps", 5)
        )
        self.global_min_answer_words = int(
            self.params.get("global_min_answer_words", 45)
        )
        self.global_max_answer_words = int(
            self.params.get("global_max_answer_words", 160)
        )
        self._depth_config_overrides = {
            key: int(provided_params[key])
            for key in (
                "global_min_frames",
                "global_min_reasoning_steps",
                "global_max_reasoning_steps",
                "global_min_answer_words",
                "global_max_answer_words",
            )
            if key in provided_params
        }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return dataset.map(lambda row: self.score(dict(row)))

    def score(self, row: dict[str, Any]) -> dict[str, Any]:
        qa_items = row.get("qa_items") or []
        if not isinstance(qa_items, list) or not qa_items:
            raise ValueError("VideoEspresso quality scoring requires non-empty qa_items.")
        input_stage = self._resolve_input_stage(row)
        depth_config = self._resolve_depth_config(row)
        qa_quality = [self._score_qa_item(item, depth_config) for item in qa_items]
        multimodal_quality = []
        if input_stage == "step3":
            multimodal_quality = [
                self._score_multimodal_cot_item(item)
                for item in qa_items
            ]
        return {
            "schema_version": VIDEOESPRESSO_QUALITY_REPORT_SCHEMA_VERSION,
            "input_stage": input_stage,
            "video": dict(row.get("video") or {}),
            "source_schema_version": str(row.get("schema_version") or ""),
            "quality_config": {
                "caption_copy_threshold": self.caption_copy_threshold,
                "clip_min_score": self.clip_min_score,
                "temporal_min_score": self.temporal_min_score,
                "min_task_diversity": self.min_task_diversity,
                "min_reasoning_axis_diversity": self.min_reasoning_axis_diversity,
                **depth_config,
            },
            "summary": self._build_summary(
                qa_quality=qa_quality,
                multimodal_quality=multimodal_quality,
                qa_items=qa_items,
            ),
            "qa_quality": qa_quality,
            "multimodal_cot_quality": multimodal_quality,
        }

    def _resolve_input_stage(self, row: dict[str, Any]) -> str:
        if self.input_stage in {"step2", "step3"}:
            return self.input_stage
        for item in row.get("qa_items") or []:
            if isinstance(item, dict) and isinstance(item.get("multimodal_cot"), dict):
                return "step3"
        return "step2"

    def _resolve_depth_config(self, row: dict[str, Any]) -> dict[str, int]:
        depth_config = {
            "global_min_frames": self.global_min_frames,
            "global_min_reasoning_steps": self.global_min_reasoning_steps,
            "global_max_reasoning_steps": self.global_max_reasoning_steps,
            "global_min_answer_words": self.global_min_answer_words,
            "global_max_answer_words": self.global_max_answer_words,
        }
        generation = row.get("generation") if isinstance(row.get("generation"), dict) else {}
        generated_config = generation.get("reasoning_scope_config")
        if isinstance(generated_config, dict):
            for key in depth_config:
                try:
                    value = int(generated_config.get(key))
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    depth_config[key] = value
        depth_config.update(self._depth_config_overrides)
        return depth_config

    def _score_qa_item(
        self,
        item: dict[str, Any],
        depth_config: dict[str, int],
    ) -> dict[str, Any]:
        issues = []
        task = canonicalize_videoespresso_task(item.get("task"))
        reasoning_axis = str(item.get("reasoning_axis") or "")
        raw_reasoning_scope = str(item.get("reasoning_scope") or "").strip()
        reasoning_scope = raw_reasoning_scope or LOCAL_REASONING_SCOPE
        question = str(item.get("question") or "")
        answer = str(item.get("answer") or "")
        reasoning_steps = [
            step for step in item.get("reasoning_steps") or [] if str(step).strip()
        ]
        source_core_frame_ids = [
            str(frame_id)
            for frame_id in item.get("source_core_frame_ids") or []
            if str(frame_id)
        ]
        evidence_frames = [
            frame for frame in item.get("evidence_frames") or [] if isinstance(frame, dict)
        ]
        evidence_ids = {
            str(frame.get("core_frame_id") or "")
            for frame in evidence_frames
            if str(frame.get("core_frame_id") or "")
        }
        if task not in VIDEOESPRESSO_TASK_TAXONOMY:
            issues.append("unknown_task")
        if reasoning_axis not in VIDEOESPRESSO_REASONING_AXES:
            issues.append("missing_or_unknown_reasoning_axis")
        if reasoning_scope not in VIDEOESPRESSO_REASONING_SCOPES:
            issues.append("missing_or_unknown_reasoning_scope")
        if self._is_shallow_question(question):
            issues.append("shallow_question")
        if len(source_core_frame_ids) < 2:
            issues.append("single_frame_reasoning")
        if set(source_core_frame_ids) - evidence_ids:
            issues.append("evidence_frame_coverage_gap")
        if self._answer_copies_caption(answer, evidence_frames):
            issues.append("caption_copy_answer")
        answer_words = len(answer.split())
        if reasoning_scope == GLOBAL_REASONING_SCOPE:
            if len(source_core_frame_ids) < depth_config["global_min_frames"]:
                issues.append("global_reasoning_too_few_frames")
            if len(reasoning_steps) < depth_config["global_min_reasoning_steps"]:
                issues.append("global_reasoning_too_few_steps")
            if len(reasoning_steps) > depth_config["global_max_reasoning_steps"]:
                issues.append("global_reasoning_too_many_steps")
            if answer_words < depth_config["global_min_answer_words"]:
                issues.append("global_answer_too_short")
            if answer_words > depth_config["global_max_answer_words"]:
                issues.append("global_answer_too_long")
        elif reasoning_scope == LOCAL_REASONING_SCOPE and len(reasoning_steps) > 3:
            issues.append("local_reasoning_too_many_steps")
        return {
            "qa_id": str(item.get("id") or ""),
            "task": task,
            "reasoning_axis": reasoning_axis,
            "reasoning_scope": reasoning_scope,
            "score": self._score_from_issues(issues),
            "issues": sorted(set(issues)),
            "metrics": {
                "supporting_frames": len(source_core_frame_ids),
                "reasoning_steps": len(reasoning_steps),
                "answer_words": answer_words,
            },
        }

    def _score_multimodal_cot_item(self, item: dict[str, Any]) -> dict[str, Any]:
        issues = []
        multimodal_cot = item.get("multimodal_cot") or {}
        text_evidence = multimodal_cot.get("text_evidence") or {}
        source_ids = {
            str(frame_id)
            for frame_id in item.get("source_core_frame_ids") or []
            if str(frame_id)
        }
        selected_ids = {
            str(caption.get("core_frame_id") or "")
            for caption in text_evidence.get("selected_core_captions") or []
            if isinstance(caption, dict)
        }
        if source_ids - selected_ids:
            issues.append("incomplete_selected_caption_coverage")
        key_items = [
            key_item
            for key_item in text_evidence.get("key_items") or []
            if isinstance(key_item, dict)
        ]
        if any(self._is_abstract_phrase(str(item.get("phrase") or "")) for item in key_items):
            issues.append("abstract_key_item")
        spatial_annotations = [
            item
            for item in multimodal_cot.get("spatial_annotations") or []
            if isinstance(item, dict)
        ]
        temporal_annotations = [
            item
            for item in multimodal_cot.get("temporal_annotations") or []
            if isinstance(item, dict)
        ]
        if key_items and not spatial_annotations:
            issues.append("missing_spatial_grounding")
        if any(float(item.get("clip_score") or 0.0) < self.clip_min_score for item in spatial_annotations):
            issues.append("weak_clip_alignment")
        temporal_ids = {
            str(item.get("matched_core_frame_id") or "")
            for item in temporal_annotations
            if str(item.get("matched_core_frame_id") or "")
        }
        if source_ids - temporal_ids:
            issues.append("incomplete_temporal_coverage")
        if any(float(item.get("bge_score") or 0.0) < self.temporal_min_score for item in temporal_annotations):
            issues.append("weak_temporal_match")
        return {
            "qa_id": str(item.get("id") or ""),
            "score": self._score_from_issues(issues),
            "issues": sorted(set(issues)),
            "coverage": {
                "source_frames": len(source_ids),
                "selected_core_captions": len(selected_ids),
                "spatial_annotations": len(spatial_annotations),
                "temporal_annotations": len(temporal_annotations),
            },
        }

    def _build_summary(
        self,
        qa_quality: list[dict[str, Any]],
        multimodal_quality: list[dict[str, Any]],
        qa_items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        task_counts = Counter(canonicalize_videoespresso_task(item.get("task")) for item in qa_items)
        axis_counts = Counter(str(item.get("reasoning_axis") or "") for item in qa_items)
        scope_counts = Counter(
            str(item.get("reasoning_scope") or LOCAL_REASONING_SCOPE) for item in qa_items
        )
        issue_counts = Counter()
        for record in qa_quality + multimodal_quality:
            issue_counts.update(record.get("issues") or [])
        summary_issues = []
        if len([task for task in task_counts if task]) < self.min_task_diversity:
            summary_issues.append("low_task_diversity")
        if len([axis for axis in axis_counts if axis]) < self.min_reasoning_axis_diversity:
            summary_issues.append("low_reasoning_axis_diversity")
        issue_counts.update(summary_issues)
        scores = [float(item.get("score") or 0.0) for item in qa_quality + multimodal_quality]
        return {
            "qa_items": len(qa_items),
            "average_score": round(sum(scores) / len(scores), 6) if scores else 0.0,
            "task_distribution": dict(sorted(task_counts.items())),
            "reasoning_axis_distribution": dict(sorted(axis_counts.items())),
            "reasoning_scope_distribution": dict(sorted(scope_counts.items())),
            "issue_counts": dict(sorted(issue_counts.items())),
        }

    @staticmethod
    def _score_from_issues(issues: list[str]) -> float:
        return round(max(0.0, 1.0 - 0.2 * len(set(issues))), 6)

    @staticmethod
    def _is_shallow_question(question: str) -> bool:
        normalized = " ".join(question.lower().strip().split())
        return normalized.startswith(SHALLOW_QUESTION_PREFIXES)

    def _answer_copies_caption(
        self,
        answer: str,
        evidence_frames: list[dict[str, Any]],
    ) -> bool:
        normalized_answer = self._normalize_text(answer)
        if len(normalized_answer) < 16:
            return False
        for frame in evidence_frames:
            caption = self._normalize_text(str(frame.get("caption") or ""))
            if not caption:
                continue
            if normalized_answer == caption:
                return True
            similarity = difflib.SequenceMatcher(None, normalized_answer, caption).ratio()
            if similarity >= self.caption_copy_threshold:
                return True
        return False

    @staticmethod
    def _normalize_text(value: str) -> str:
        return " ".join(value.lower().strip().rstrip(".!?").split())

    @staticmethod
    def _is_abstract_phrase(phrase: str) -> bool:
        normalized = " ".join(phrase.lower().replace("-", " ").split())
        tokens = set(normalized.split())
        return normalized in ABSTRACT_KEY_ITEM_PHRASES or bool(tokens & ABSTRACT_KEY_ITEM_PHRASES)


__all__ = [
    "VIDEOESPRESSO_QUALITY_REPORT_SCHEMA_VERSION",
    "VideoEspressoQualityScoringOperation",
]

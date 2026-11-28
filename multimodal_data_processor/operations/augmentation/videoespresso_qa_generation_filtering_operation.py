from __future__ import annotations

from typing import Any, Optional

from .video_augmentation_operator import VideoAugmentationOperation
from .video_core_frame_selection_operation import DEFAULT_DEEPSEEK_CONFIG_PATH
from .video_cot_evidence_annotation_operation import (
    VIDEOESPRESSO_HIGH_LEVEL_TASKS,
    VIDEOESPRESSO_REASONING_AXES,
    VIDEOESPRESSO_TASK_REASONING_AXES,
    VIDEOESPRESSO_TASK_SCHEDULE,
    VIDEOESPRESSO_TASK_TAXONOMY,
    canonicalize_videoespresso_task,
)
from .video_qae_materialization_operation import parse_llm_json_payload
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.llm_api_config import (
    OpenAICompatibleConfig,
    create_openai_compatible_client,
    load_openai_compatible_config,
)
from ...utils.video_ops_utils import unique_preserve_order


VIDEOESPRESSO_QA_COMPACT_SCHEMA_VERSION = "videoespresso_reasoning_qa_compact_v2"
LOCAL_REASONING_SCOPE = "local_grounded"
GLOBAL_REASONING_SCOPE = "global_reasoning"
VIDEOESPRESSO_REASONING_SCOPES = (
    LOCAL_REASONING_SCOPE,
    GLOBAL_REASONING_SCOPE,
)

LOW_INFORMATION_CAPTION_MARKERS = {
    "entirely black",
    "no visible people",
    "no visible",
    "end screen",
    "subscribe now",
    "title card",
    "black screen",
    "blank screen",
}

HIGH_INFORMATION_CAPTION_MARKERS = {
    "character",
    "person",
    "people",
    "woman",
    "man",
    "girl",
    "boy",
    "holds",
    "holding",
    "points",
    "gestures",
    "walks",
    "interact",
    "conversation",
    "table",
    "food",
    "sign",
    "text",
    "device",
    "phone",
    "key",
    "expression",
    "distressed",
    "surprised",
    "smiles",
}

VIDEOESPRESSO_CAPTION_GROUP_QA_PROMPT = """
You are generating VideoEspresso-style open-ended video reasoning QA candidates.

Use only the provided caption group. Do not use outside knowledge. Generate
questions that need comparing multiple captions, inferring causality, narrative
progression, role/state shifts, intent, interaction, or scene-level situation.
Do not ask single-frame lookup questions and do not copy a caption as the answer.

VideoEspresso task taxonomy:
{task_taxonomy}

Assigned task slots:
{assigned_task_slots}

Reasoning axis candidates:
{reasoning_axes}

Return exactly {candidate_count} candidate QA items as one JSON object:
{{
  "qa_items": [
    {{
      "task": "Event Dynamic",
      "reasoning_axis": "temporal_change",
      "reasoning_scope": "global_reasoning",
      "question": "How does the visible situation develop from the initial state through the intermediate reaction to the final outcome, and what overall change does this progression reveal?",
      "answer": "The sequence begins with a visibly tense situation, then an intermediate reaction shows that the people recognize and respond to the change. In the final caption, their posture and expressions become more relaxed. Taken together, the three moments reveal a coherent transition from uncertainty through response to a calmer outcome.",
      "supporting_caption_frame_ids": ["caption_frame_000001", "caption_frame_000002", "caption_frame_000003"],
      "evidence_summary": "The captions establish an initial state, intermediate reaction, and final outcome.",
      "reasoning_steps": [
        "Identify the earlier visible state.",
        "Trace the intermediate reaction.",
        "Connect the final outcome to the earlier evidence."
      ]
    }}
  ]
}}

Rules:
1. task and reasoning_scope must match the assigned slot order cyclically.
2. reasoning_axis must be compatible with task.
3. For local_grounded, question must be under 24 English words, answer under
   80 English words, use 2 or 3 evidence-grounded steps, and cite at least 2 frames.
4. For global_reasoning, write a 25-45 word question and a
   {global_min_answer_words}-{global_max_answer_words} word answer, use
   {global_min_reasoning_steps}-{global_max_reasoning_steps} evidence-grounded
   steps, and cite at least {global_min_frames} necessary frames. The
   reasoning must connect an initial state, intermediate development, final
   outcome, and interpretation rather than list independent observations.
5. Keep every reasoning step concise and explicitly grounded in the captions.
6. evidence_summary must summarize cross-caption evidence.
7. supporting_caption_frame_ids must contain at least 2 distinct caption_frame_id
   values from the candidate caption-group frames, and every selected frame must
   be necessary for answering the question.
8. Treat assigned task slots as hard target labels. Do not substitute a nearby
   easier task when the assigned task is visually supportable.
9. Prefer causal, theme, influence, role, interaction, and situation reasoning when supported.
10. For Causal Analysis, answer a why/effect/intent question rather than only
   narrating what changed. For Role Analysis, infer a visible function,
   responsibility, or social position rather than only describing behavior.
11. If a global_reasoning slot is assigned, do not downgrade it to local_grounded.
12. Treat captions as noisy observations. Conflicting OCR, names, identity
    labels, or locations are not evidence of a temporal change. Use invariant
    visible actions, objects, expressions, and settings instead.
13. Use uncertainty language for interpretation. Do not invent criminal intent,
    personal relationships, hidden motives, or off-screen events unless multiple
    captions directly support them.

Caption group:
{caption_group_text}
"""

VIDEOESPRESSO_QA_FILTER_PROMPT = """
You are filtering VideoEspresso QA candidates.

Accept only QA items that are answerable from the provided caption group and
require multi-caption reasoning. Reject hallucinated, factually unsupported,
subjective, overly vague, single-frame lookup, caption-copy, or shallow questions.

Return one JSON object:
{{
  "accepted_qa_indices": [1],
  "rejected_qa_items": [
    {{"index": 2, "reason": "single-frame lookup"}}
  ]
}}

Rules:
1. accepted_qa_indices are 1-based indices from Candidate QA items.
2. Accept at most {qa_count} items.
3. Prefer task and reasoning-axis diversity when several candidates are valid.
4. Do not accept candidates whose answer adds details absent from captions.
5. If at least one target-task candidate is valid, keep it instead of replacing
   it with a more generic Event Dynamic or Contextual Analysis candidate.
6. If a valid Causal Analysis, Theme Analysis, Influence Analysis, or Role
   Analysis candidate is assigned, keep at least one such high-level candidate
   before generic Narrative/Event/Contextual alternatives.
7. Reject candidates whose supporting_caption_frame_ids contain fewer than 2
   distinct caption frames or whose answer can be supported by one frame alone.
8. If at least one valid global_reasoning candidate exists, keep at least one.
9. Reject global_reasoning candidates that merely list frames; they must connect
   an initial state, intermediate cue or action, outcome, and overall interpretation.
10. Classify every candidate exactly once: each index must appear in either
    accepted_qa_indices or rejected_qa_items with a non-empty reason.
11. Treat captions as noisy observations. Reject candidates that use conflicting
    OCR, names, identity labels, or locations as evidence of a temporal change.
12. Reject unsupported intent, criminal activity, personal relationships, hidden
    motives, or off-screen events. Accept cautious interpretation only when at
    least two captions provide direct visible support.

Caption group:
{caption_group_text}

Candidate QA items:
{candidate_text}
"""


class VideoEspressoQaGenerationFilteringOperation(VideoAugmentationOperation):
    """Generate QA from caption groups, then filter candidates with the same LLM."""

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "Generate and LLM-filter VideoEspresso QA from caption groups.",
        "params": {
            "caption_groups_key": {
                "type": "string",
                "required": False,
                "default": "caption_groups",
            },
            "compact_schema_version": {
                "type": "string",
                "required": False,
                "default": VIDEOESPRESSO_QA_COMPACT_SCHEMA_VERSION,
            },
            "generator_prompt_version": {"type": "string", "required": False, "default": ""},
            "qa_per_caption_group": {"type": "integer", "required": False, "default": 2},
            "qa_candidate_multiplier": {"type": "integer", "required": False, "default": 2},
            "llm_config_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_DEEPSEEK_CONFIG_PATH,
            },
            "llm_base_url": {"type": "string", "required": False, "default": None},
            "llm_api_key": {"type": "string", "required": False, "default": None},
            "llm_model": {"type": "string", "required": False, "default": None},
            "temperature": {"type": "number", "required": False, "default": 0.0},
            "max_tokens": {"type": "integer", "required": False, "default": 4096},
            "qa_json_retry_count": {"type": "integer", "required": False, "default": 1},
            "filter_json_retry_count": {"type": "integer", "required": False, "default": 1},
            "max_caption_groups": {"type": "integer", "required": False, "default": 0},
            "min_caption_group_information_score": {
                "type": "number",
                "required": False,
                "default": 0.0,
            },
            "required_task_slots": {"type": "array", "required": False, "default": None},
            "required_reasoning_axis_slots": {
                "type": "array",
                "required": False,
                "default": None,
            },
            "global_reasoning_ratio": {"type": "number", "required": False, "default": 0.0},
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
        super().__init__(params)
        self.caption_groups_key = self.params.get("caption_groups_key", "caption_groups")
        self.compact_schema_version = self.params.get(
            "compact_schema_version",
            VIDEOESPRESSO_QA_COMPACT_SCHEMA_VERSION,
        )
        self.generator_prompt_version = self.params.get("generator_prompt_version", "")
        self.qa_per_caption_group = int(self.params.get("qa_per_caption_group", 2))
        self.qa_candidate_multiplier = int(self.params.get("qa_candidate_multiplier", 2))
        self.llm_config_path = str(
            self.params.get("llm_config_path") or DEFAULT_DEEPSEEK_CONFIG_PATH
        )
        self.llm_base_url = self.params.get("llm_base_url")
        self.llm_api_key = self.params.get("llm_api_key")
        self.llm_model = self.params.get("llm_model")
        self.temperature = float(self.params.get("temperature", 0.0))
        self.max_tokens = int(self.params.get("max_tokens", 4096))
        self.qa_json_retry_count = max(0, int(self.params.get("qa_json_retry_count", 1)))
        self.filter_json_retry_count = max(
            0,
            int(self.params.get("filter_json_retry_count", 1)),
        )
        self.max_caption_groups = max(0, int(self.params.get("max_caption_groups", 0)))
        self.min_caption_group_information_score = float(
            self.params.get("min_caption_group_information_score", 0.0)
        )
        self.required_task_slots = self._normalize_required_task_slots(
            self.params.get("required_task_slots")
        )
        self.required_reasoning_axis_slots = self._normalize_required_reasoning_axis_slots(
            self.params.get("required_reasoning_axis_slots")
        )
        self.global_reasoning_ratio = float(self.params.get("global_reasoning_ratio", 0.0))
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
        self._llm_client = None
        self._llm_api_config = self._resolve_deepseek_api_config()

        if self.qa_per_caption_group <= 0:
            raise ValueError("qa_per_caption_group must be positive.")
        if self.qa_candidate_multiplier <= 0:
            raise ValueError("qa_candidate_multiplier must be positive.")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if not 0.0 <= self.global_reasoning_ratio <= 1.0:
            raise ValueError("global_reasoning_ratio must be between 0.0 and 1.0.")
        if self.global_min_frames < 3:
            raise ValueError("global_min_frames must be at least 3.")
        if not 3 <= self.global_min_reasoning_steps <= self.global_max_reasoning_steps:
            raise ValueError(
                "global reasoning step limits must satisfy 3 <= min <= max."
            )
        if not 1 <= self.global_min_answer_words <= self.global_max_answer_words:
            raise ValueError(
                "global answer word limits must satisfy 1 <= min <= max."
            )

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        def annotate_row(row):
            row = dict(row)
            return self.annotate(
                caption_groups=row.get(self.caption_groups_key) or [],
                video_id=row.get("video_id") or row.get("id") or row.get("source_id"),
                video_path=row.get("video_path") or row.get("video_uri") or row.get("source_uri"),
            )

        return dataset.map(annotate_row)

    def annotate(
        self,
        caption_groups: list[dict[str, Any]],
        video_id: Any = None,
        video_path: Any = None,
    ) -> dict[str, Any]:
        input_caption_groups = self._validate_caption_groups(caption_groups)
        caption_groups, prefiltered_caption_group_ids = self._select_caption_groups_for_generation(
            input_caption_groups
        )
        qa_items, skipped_caption_group_ids = self._generate_filtered_qa_items(caption_groups)
        compact = {
            "schema_version": self.compact_schema_version,
            "video": {
                "id": str(video_id or ""),
                "path": str(video_path or ""),
            },
            "generation": {
                "qa_model": self.llm_model,
                "filter_model": self.llm_model,
                "generator_prompt_version": str(self.generator_prompt_version or ""),
                "reasoning_scope_config": {
                    "global_reasoning_ratio": self.global_reasoning_ratio,
                    "global_min_frames": self.global_min_frames,
                    "global_min_reasoning_steps": self.global_min_reasoning_steps,
                    "global_max_reasoning_steps": self.global_max_reasoning_steps,
                    "global_min_answer_words": self.global_min_answer_words,
                    "global_max_answer_words": self.global_max_answer_words,
                },
                "selected_caption_group_ids": [
                    group["caption_group_id"] for group in caption_groups
                ],
                "prefiltered_caption_group_ids": prefiltered_caption_group_ids,
                "skipped_caption_group_ids": skipped_caption_group_ids,
            },
            "counts": {
                "input_caption_groups": len(input_caption_groups),
                "caption_groups": len(caption_groups),
                "caption_frames": sum(len(group.get("frames") or []) for group in caption_groups),
                "prefiltered_caption_groups": len(prefiltered_caption_group_ids),
                "qa_items": len(qa_items),
                "skipped_caption_groups": len(skipped_caption_group_ids),
            },
            "caption_groups": caption_groups,
            "qa_items": qa_items,
        }
        self._validate_compact_schema(compact)
        return compact

    def _select_caption_groups_for_generation(
        self,
        caption_groups: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        if self.max_caption_groups <= 0 and self.min_caption_group_information_score <= 0:
            return caption_groups, []

        scored_groups = [
            (self._caption_group_information_score(group), index, group)
            for index, group in enumerate(caption_groups)
        ]
        candidates = [
            (score, index, group)
            for score, index, group in scored_groups
            if score >= self.min_caption_group_information_score
        ]
        if not candidates:
            best_score = max(score for score, _index, _group in scored_groups)
            raise ValueError(
                "VideoEspresso Step 2 caption-group prefilter removed every group; "
                f"best information score was {best_score:.2f}, threshold is "
                f"{self.min_caption_group_information_score:.2f}."
            )
        if self.max_caption_groups > 0 and len(candidates) > self.max_caption_groups:
            candidates = sorted(candidates, key=lambda item: (-item[0], item[1]))[
                : self.max_caption_groups
            ]
        selected_indices = {index for _score, index, _group in candidates}
        selected_groups = [
            group for index, group in enumerate(caption_groups) if index in selected_indices
        ]
        prefiltered_group_ids = [
            group["caption_group_id"]
            for index, group in enumerate(caption_groups)
            if index not in selected_indices
        ]
        return selected_groups, prefiltered_group_ids

    @staticmethod
    def _caption_group_information_score(group: dict[str, Any]) -> float:
        frames = group.get("frames") or []
        score = min(len(frames), 6) * 2.0
        for frame in frames:
            caption = str(frame.get("caption") or "").lower()
            score += min(len(caption.split()) / 18.0, 4.0)
            score += sum(1.0 for marker in HIGH_INFORMATION_CAPTION_MARKERS if marker in caption)
            score -= sum(3.0 for marker in LOW_INFORMATION_CAPTION_MARKERS if marker in caption)
            if "subscribe" in caption or "joblo" in caption:
                score -= 8.0
            if "entirely black" in caption:
                score -= 8.0
        return score

    def _generate_filtered_qa_items(
        self,
        caption_groups: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        qa_items = []
        skipped_caption_group_ids = []
        for group_index, group in enumerate(caption_groups):
            if len(group.get("frames") or []) < 2:
                skipped_caption_group_ids.append(group["caption_group_id"])
                continue
            assigned_tasks = self._assigned_tasks_for_group(group_index)
            assigned_axes = self._assigned_reasoning_axes_for_group(group_index)
            assigned_scopes = self._assigned_reasoning_scopes_for_group(
                group_index,
                frame_count=len(group.get("frames") or []),
            )
            candidate_count = self.qa_per_caption_group * self.qa_candidate_multiplier
            candidates = self._generate_valid_candidates(
                group=group,
                assigned_tasks=assigned_tasks,
                assigned_axes=assigned_axes,
                assigned_scopes=assigned_scopes,
                candidate_count=candidate_count,
            )
            accepted = self._filter_candidates(group, candidates, assigned_tasks)
            if not accepted:
                skipped_caption_group_ids.append(group["caption_group_id"])
                continue
            for item in accepted[: self.qa_per_caption_group]:
                qa_index = len(qa_items) + 1
                evidence_frames = self._evidence_frames_for_supporting_caption_ids(
                    group,
                    item["supporting_caption_frame_ids"],
                )
                qa_items.append(
                    {
                        "id": f"qa_{qa_index:06d}",
                        "task": item["task"],
                        "reasoning_axis": item["reasoning_axis"],
                        "reasoning_scope": item["reasoning_scope"],
                        "question": item["question"],
                        "answer": item["answer"],
                        "reasoning_steps": item["reasoning_steps"],
                        "evidence_summary": item["evidence_summary"],
                        "source_caption_group_id": group["caption_group_id"],
                        "source_core_frame_ids": [
                            frame["core_frame_id"] for frame in evidence_frames
                        ],
                        "evidence_frames": evidence_frames,
                        "generated_by": self.llm_model,
                        "filtered_by": self.llm_model,
                    }
                )
        if not qa_items:
            raise ValueError(
                "VideoEspresso Step 2 produced no qa_items; all caption groups "
                f"were rejected by the LLM filter: {skipped_caption_group_ids}."
            )
        return qa_items, skipped_caption_group_ids

    def _generate_valid_candidates(
        self,
        group: dict[str, Any],
        assigned_tasks: list[str],
        assigned_axes: list[str | None],
        assigned_scopes: list[str],
        candidate_count: int,
    ) -> list[dict[str, Any]]:
        last_error = ""
        for retry_index in range(self.qa_json_retry_count + 1):
            try:
                payload = self._call_caption_group_qa_generator(
                    group=group,
                    assigned_tasks=assigned_tasks,
                    assigned_axes=assigned_axes,
                    assigned_scopes=assigned_scopes,
                    candidate_count=candidate_count,
                    retry_error=last_error if retry_index else None,
                )
                return self._validate_qa_payload(
                    payload=payload,
                    group=group,
                    assigned_tasks=assigned_tasks,
                    assigned_axes=assigned_axes,
                    assigned_scopes=assigned_scopes,
                    candidate_count=candidate_count,
                )
            except ValueError as exc:
                last_error = str(exc)
                if retry_index >= self.qa_json_retry_count:
                    raise ValueError(
                        "DeepSeek QA generator failed validation for "
                        f"{group['caption_group_id']} after {retry_index + 1} "
                        f"attempt(s): {last_error}"
                    ) from exc
        raise RuntimeError("Unreachable QA generation retry state.")

    def _filter_candidates(
        self,
        group: dict[str, Any],
        candidates: list[dict[str, Any]],
        assigned_tasks: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        last_error = ""
        for retry_index in range(self.filter_json_retry_count + 1):
            try:
                payload = self._call_qa_filter(
                    group=group,
                    candidates=candidates,
                    retry_error=last_error if retry_index else None,
                )
                accepted_indices = self._validate_filter_payload(payload, candidates)
                explicitly_rejected_indices = self._explicitly_rejected_filter_indices(
                    payload,
                    candidates,
                )
                accepted = [candidates[index - 1] for index in accepted_indices]
                accepted = self._preserve_required_high_level_candidates(
                    accepted=accepted,
                    candidates=candidates,
                    explicitly_rejected_indices=explicitly_rejected_indices,
                    assigned_tasks=assigned_tasks or [],
                )
                return accepted
            except ValueError as exc:
                last_error = str(exc)
                if retry_index >= self.filter_json_retry_count:
                    raise ValueError(
                        "DeepSeek QA filter failed validation for "
                        f"{group['caption_group_id']} after {retry_index + 1} "
                        f"attempt(s): {last_error}"
                    ) from exc
        raise RuntimeError("Unreachable QA filter retry state.")

    def _preserve_required_high_level_candidates(
        self,
        accepted: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        explicitly_rejected_indices: set[int],
        assigned_tasks: list[str],
    ) -> list[dict[str, Any]]:
        if not accepted:
            return accepted
        required_high_level_tasks = [
            task
            for task in unique_preserve_order(
                canonicalize_videoespresso_task(task) for task in assigned_tasks
            )
            if task in VIDEOESPRESSO_HIGH_LEVEL_TASKS
        ]
        if not required_high_level_tasks:
            return accepted

        accepted_tasks = {
            canonicalize_videoespresso_task(item.get("task")) for item in accepted
        }
        accepted_ids = {id(item) for item in accepted}
        changed = False
        for task in required_high_level_tasks:
            if task in accepted_tasks:
                continue
            candidate = next(
                (
                    item
                    for index, item in enumerate(candidates, start=1)
                    if canonicalize_videoespresso_task(item.get("task")) == task
                    and id(item) not in accepted_ids
                    and index not in explicitly_rejected_indices
                ),
                None,
            )
            if candidate is None:
                continue
            if len(accepted) < self.qa_per_caption_group:
                accepted.append(candidate)
                accepted_ids.add(id(candidate))
                accepted_tasks.add(task)
                changed = True
                continue
            replace_index = next(
                (
                    index
                    for index in range(len(accepted) - 1, -1, -1)
                    if canonicalize_videoespresso_task(accepted[index].get("task"))
                    not in VIDEOESPRESSO_HIGH_LEVEL_TASKS
                    and accepted[index].get("reasoning_scope")
                    != GLOBAL_REASONING_SCOPE
                ),
                None,
            )
            if replace_index is None:
                continue
            accepted_ids.discard(id(accepted[replace_index]))
            accepted[replace_index] = candidate
            accepted_ids.add(id(candidate))
            accepted_tasks.add(task)
            changed = True

        if not changed:
            return accepted

        task_order = {
            task: index
            for index, task in enumerate(
                unique_preserve_order(
                    canonicalize_videoespresso_task(task) for task in assigned_tasks
                )
            )
        }
        candidate_order = {id(item): index for index, item in enumerate(candidates)}
        return sorted(
            accepted,
            key=lambda item: (
                task_order.get(canonicalize_videoespresso_task(item.get("task")), 10_000),
                candidate_order.get(id(item), 10_000),
            ),
        )

    def _call_caption_group_qa_generator(
        self,
        group: dict[str, Any],
        assigned_tasks: list[str],
        assigned_axes: list[str | None],
        assigned_scopes: list[str],
        candidate_count: int,
        retry_error: str | None = None,
    ) -> dict[str, Any]:
        prompt = VIDEOESPRESSO_CAPTION_GROUP_QA_PROMPT.format(
            task_taxonomy="\n".join(f"- {task}" for task in VIDEOESPRESSO_TASK_TAXONOMY),
            assigned_task_slots="\n".join(
                self._format_assigned_task_slot(
                    index,
                    task,
                    assigned_axes[index - 1],
                    assigned_scopes[index - 1],
                )
                for index, task in enumerate(assigned_tasks, start=1)
            ),
            reasoning_axes="\n".join(f"- {axis}" for axis in VIDEOESPRESSO_REASONING_AXES),
            candidate_count=candidate_count,
            caption_group_text=self._format_caption_group(group),
            global_min_frames=self.global_min_frames,
            global_min_reasoning_steps=self.global_min_reasoning_steps,
            global_max_reasoning_steps=self.global_max_reasoning_steps,
            global_min_answer_words=self.global_min_answer_words,
            global_max_answer_words=self.global_max_answer_words,
        )
        if retry_error:
            prompt += (
                "\nPrevious output failed validation:\n"
                f"{retry_error}\nRegenerate the full compact JSON object."
            )
        return self._chat_json(prompt, caller="DeepSeek QA generator")

    def _call_qa_filter(
        self,
        group: dict[str, Any],
        candidates: list[dict[str, Any]],
        retry_error: str | None = None,
    ) -> dict[str, Any]:
        prompt = VIDEOESPRESSO_QA_FILTER_PROMPT.format(
            qa_count=self.qa_per_caption_group,
            caption_group_text=self._format_caption_group(group),
            candidate_text=self._format_candidate_qa_items(candidates),
        )
        if retry_error:
            prompt += (
                "\nPrevious output failed validation:\n"
                f"{retry_error}\nRegenerate the filter JSON object."
            )
        return self._chat_json(prompt, caller="DeepSeek QA filter")

    def _chat_json(self, prompt: str, caller: str) -> dict[str, Any]:
        response = self._resolve_llm_client().chat(
            messages=[{"role": "user", "content": prompt}],
            model=self.llm_model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            max_tokens=self.max_tokens,
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", "")
        if not content.strip():
            raise ValueError(f"{caller} returned empty content; finish_reason={finish_reason!r}.")
        payload = parse_llm_json_payload(content)
        if not isinstance(payload, dict):
            raise ValueError(
                f"{caller} returned invalid JSON; finish_reason={finish_reason!r}; "
                f"content={content[:200]!r}"
            )
        return payload

    def _resolve_deepseek_api_config(self) -> OpenAICompatibleConfig:
        explicit_config_values = any(
            self.params.get(key)
            for key in ("llm_base_url", "llm_api_key", "llm_model")
        )
        if explicit_config_values:
            config = OpenAICompatibleConfig(
                base_url=str(self.llm_base_url or ""),
                api_key=str(self.llm_api_key or ""),
                model=str(self.llm_model or ""),
                config_path=self.llm_config_path,
            )
        else:
            try:
                config = load_openai_compatible_config(
                    self.llm_config_path,
                    require_complete=True,
                )
            except ValueError as exc:
                raise ValueError(
                    "VideoEspresso Step 2 requires llm_base_url, llm_api_key, "
                    "and llm_model=deepseek-v4-flash, or a complete "
                    f"llm_config_path={self.llm_config_path}."
                ) from exc
        if not config.base_url or not config.api_key or config.model != "deepseek-v4-flash":
            raise ValueError(
                "VideoEspresso Step 2 requires llm_base_url, llm_api_key, "
                "and llm_model=deepseek-v4-flash."
            )
        self.llm_base_url = config.base_url
        self.llm_api_key = config.api_key
        self.llm_model = config.model
        return config

    def _resolve_llm_client(self):
        if self._llm_client is None:
            self._llm_client = create_openai_compatible_client(config=self._llm_api_config)
        return self._llm_client

    @staticmethod
    def _validate_caption_groups(caption_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(caption_groups, list) or not caption_groups:
            raise ValueError("VideoEspresso Step 2 requires non-empty caption_groups.")
        normalized = []
        seen_group_ids = set()
        for group in caption_groups:
            if not isinstance(group, dict):
                raise ValueError("Each caption group must be a dict.")
            group_id = str(group.get("caption_group_id") or "").strip()
            if not group_id:
                raise ValueError("Caption group is missing caption_group_id.")
            if group_id in seen_group_ids:
                raise ValueError(f"Duplicate caption_group_id: {group_id}")
            frames = group.get("frames")
            if not isinstance(frames, list) or not frames:
                raise ValueError(f"Caption group {group_id} requires non-empty frames.")
            normalized_frames = []
            seen_frame_ids = set()
            for frame in frames:
                frame_id = str(frame.get("caption_frame_id") or "").strip()
                if not frame_id:
                    raise ValueError(f"Caption group {group_id} has frame missing caption_frame_id.")
                if frame_id in seen_frame_ids:
                    raise ValueError(f"Duplicate caption_frame_id in {group_id}: {frame_id}")
                caption = str(frame.get("caption") or "").strip()
                if not caption:
                    raise ValueError(f"Caption frame {frame_id} is missing caption.")
                frame_path = str(frame.get("frame_path") or "").strip()
                if not frame_path:
                    raise ValueError(f"Caption frame {frame_id} is missing frame_path.")
                seen_frame_ids.add(frame_id)
                normalized_frames.append({**dict(frame), "caption_frame_id": frame_id, "caption": caption})
            seen_group_ids.add(group_id)
            normalized.append({"caption_group_id": group_id, "frames": normalized_frames})
        return normalized

    def _validate_qa_payload(
        self,
        payload: dict[str, Any],
        group: dict[str, Any],
        assigned_tasks: list[str],
        assigned_axes: list[str | None],
        assigned_scopes: list[str],
        candidate_count: int,
    ) -> list[dict[str, Any]]:
        raw_items = payload.get("qa_items")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError(f"DeepSeek QA generator returned no qa_items for {group['caption_group_id']}.")
        if len(raw_items) != candidate_count:
            raise ValueError(
                "DeepSeek QA generator must return exactly "
                f"{candidate_count} qa_items for {group['caption_group_id']}; got {len(raw_items)}."
            )
        validated = []
        frames_by_caption_id = {
            frame["caption_frame_id"]: frame
            for frame in group.get("frames") or []
        }
        for index, raw_item in enumerate(raw_items, start=1):
            if not isinstance(raw_item, dict):
                raise ValueError(f"QA candidate {index} must be a dict.")
            task = canonicalize_videoespresso_task(raw_item.get("task"))
            reasoning_axis = str(raw_item.get("reasoning_axis") or "").strip()
            raw_reasoning_scope = str(raw_item.get("reasoning_scope") or "").strip()
            reasoning_scope = raw_reasoning_scope or LOCAL_REASONING_SCOPE
            question = str(raw_item.get("question") or "").strip()
            answer = str(raw_item.get("answer") or "").strip()
            evidence_summary = str(raw_item.get("evidence_summary") or "").strip()
            supporting_caption_frame_ids = self._validate_supporting_caption_frame_ids(
                raw_item=raw_item,
                frames_by_caption_id=frames_by_caption_id,
                candidate_index=index,
            )
            reasoning_steps = [
                str(step).strip()
                for step in raw_item.get("reasoning_steps") or []
                if str(step).strip()
            ]
            missing_fields = [
                name
                for name, value in (
                    ("task", task),
                    ("reasoning_axis", reasoning_axis),
                    ("reasoning_scope", reasoning_scope),
                    ("question", question),
                    ("answer", answer),
                    ("supporting_caption_frame_ids", supporting_caption_frame_ids),
                    ("evidence_summary", evidence_summary),
                    ("reasoning_steps", reasoning_steps),
                )
                if not value
            ]
            if missing_fields:
                raise ValueError(f"QA candidate {index} is missing fields: {missing_fields}")
            if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                raise ValueError(f"QA candidate {index} uses unknown VideoEspresso task: {task}")
            if reasoning_axis not in VIDEOESPRESSO_REASONING_AXES:
                raise ValueError(
                    f"QA candidate {index} uses unknown reasoning_axis: {reasoning_axis!r}."
                )
            if reasoning_axis not in VIDEOESPRESSO_TASK_REASONING_AXES.get(task, set()):
                raise ValueError(
                    f"QA candidate {index} uses reasoning_axis {reasoning_axis!r} "
                    f"that is incompatible with task {task!r}."
                )
            if reasoning_scope not in VIDEOESPRESSO_REASONING_SCOPES:
                raise ValueError(
                    f"QA candidate {index} uses unknown reasoning_scope: "
                    f"{reasoning_scope!r}."
                )
            if not raw_reasoning_scope and self.global_reasoning_ratio > 0.0:
                raise ValueError(
                    f"QA candidate {index} must include reasoning_scope when mixed "
                    "reasoning generation is enabled."
                )
            assigned_task = canonicalize_videoespresso_task(
                assigned_tasks[(index - 1) % len(assigned_tasks)]
            )
            if task != assigned_task:
                raise ValueError(
                    f"QA candidate {index} must use assigned task {assigned_task!r}; got {task!r}."
                )
            assigned_axis = assigned_axes[(index - 1) % len(assigned_axes)]
            if assigned_axis and reasoning_axis != assigned_axis:
                raise ValueError(
                    f"QA candidate {index} must use assigned reasoning_axis "
                    f"{assigned_axis!r}; got {reasoning_axis!r}."
                )
            assigned_scope = assigned_scopes[(index - 1) % len(assigned_scopes)]
            if reasoning_scope != assigned_scope:
                raise ValueError(
                    f"QA candidate {index} must use assigned reasoning_scope "
                    f"{assigned_scope!r}; got {reasoning_scope!r}."
                )
            if reasoning_scope == GLOBAL_REASONING_SCOPE:
                if len(supporting_caption_frame_ids) < self.global_min_frames:
                    raise ValueError(
                        f"QA candidate {index} must include at least "
                        f"{self.global_min_frames} supporting_caption_frame_ids "
                        "for global_reasoning."
                    )
                if not (
                    self.global_min_reasoning_steps
                    <= len(reasoning_steps)
                    <= self.global_max_reasoning_steps
                ):
                    raise ValueError(
                        f"QA candidate {index} must include "
                        f"{self.global_min_reasoning_steps} to "
                        f"{self.global_max_reasoning_steps} reasoning_steps for "
                        "global_reasoning."
                    )
                answer_word_count = len(answer.split())
                if answer_word_count < self.global_min_answer_words:
                    raise ValueError(
                        f"QA candidate {index} answer must contain at least "
                        f"{self.global_min_answer_words} English words for "
                        "global_reasoning."
                    )
                if answer_word_count > self.global_max_answer_words:
                    raise ValueError(
                        f"QA candidate {index} answer must contain at most "
                        f"{self.global_max_answer_words} English words for "
                        "global_reasoning."
                    )
            elif len(reasoning_steps) not in (2, 3):
                raise ValueError(f"QA candidate {index} must include 2 or 3 reasoning_steps.")
            validated.append(
                {
                    "task": task,
                    "reasoning_axis": reasoning_axis,
                    "reasoning_scope": reasoning_scope,
                    "question": question,
                    "answer": answer,
                    "supporting_caption_frame_ids": supporting_caption_frame_ids,
                    "evidence_summary": evidence_summary,
                    "reasoning_steps": reasoning_steps,
                }
            )
        return validated

    @staticmethod
    def _validate_supporting_caption_frame_ids(
        raw_item: dict[str, Any],
        frames_by_caption_id: dict[str, dict[str, Any]],
        candidate_index: int,
    ) -> list[str]:
        raw_ids = raw_item.get("supporting_caption_frame_ids")
        if not isinstance(raw_ids, list):
            raise ValueError(
                f"QA candidate {candidate_index} must include "
                "supporting_caption_frame_ids list."
            )
        caption_frame_ids = unique_preserve_order(
            str(frame_id).strip()
            for frame_id in raw_ids
            if str(frame_id).strip()
        )
        if len(caption_frame_ids) < 2:
            raise ValueError(
                f"QA candidate {candidate_index} must include at least 2 "
                "supporting_caption_frame_ids."
            )
        unknown_ids = [
            frame_id for frame_id in caption_frame_ids if frame_id not in frames_by_caption_id
        ]
        if unknown_ids:
            raise ValueError(
                f"QA candidate {candidate_index} references unknown "
                f"supporting_caption_frame_ids: {unknown_ids}."
            )
        return caption_frame_ids

    def _validate_filter_payload(
        self,
        payload: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> list[int]:
        raw_indices = payload.get("accepted_qa_indices")
        if not isinstance(raw_indices, list):
            raise ValueError("DeepSeek QA filter requires accepted_qa_indices list.")
        accepted_indices = []
        for raw_index in raw_indices:
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"DeepSeek QA filter returned invalid index {raw_index!r}.") from exc
            if index < 1 or index > len(candidates):
                raise ValueError(f"DeepSeek QA filter index out of range: {index}")
            if index not in accepted_indices:
                accepted_indices.append(index)
        if len(accepted_indices) > self.qa_per_caption_group:
            raise ValueError(
                f"DeepSeek QA filter accepted too many items: {len(accepted_indices)} "
                f"> {self.qa_per_caption_group}."
            )
        if self.global_reasoning_ratio > 0.0:
            rejected_indices = self._explicitly_rejected_filter_indices(
                payload,
                candidates,
            )
            overlap = set(accepted_indices) & rejected_indices
            if overlap:
                raise ValueError(
                    "DeepSeek QA filter classified indices as both accepted and "
                    f"rejected: {sorted(overlap)}."
                )
            classified_indices = set(accepted_indices) | rejected_indices
            expected_indices = set(range(1, len(candidates) + 1))
            if classified_indices != expected_indices:
                missing_indices = sorted(expected_indices - classified_indices)
                raise ValueError(
                    "DeepSeek QA filter must classify every candidate exactly once; "
                    f"missing indices: {missing_indices}."
                )
        return accepted_indices

    @staticmethod
    def _explicitly_rejected_filter_indices(
        payload: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> set[int]:
        rejected_indices = set()
        for item in payload.get("rejected_qa_items") or []:
            if not isinstance(item, dict) or not str(item.get("reason") or "").strip():
                continue
            try:
                index = int(item.get("index"))
            except (TypeError, ValueError):
                continue
            if 1 <= index <= len(candidates):
                rejected_indices.add(index)
        return rejected_indices

    @staticmethod
    def _format_caption_group(group: dict[str, Any]) -> str:
        frame_text = "\n".join(
            (
                f"{index}. caption_frame_id={frame.get('caption_frame_id')}; "
                f"timestamp_sec={frame.get('timestamp_sec')}; "
                f"frame_index={frame.get('frame_index')}; "
                f"caption={frame.get('caption') or ''}"
            )
            for index, frame in enumerate(group.get("frames") or [], start=1)
        )
        return f"caption_group_id={group.get('caption_group_id')}\n{frame_text}"

    @staticmethod
    def _format_candidate_qa_items(candidates: list[dict[str, Any]]) -> str:
        lines = []
        for index, item in enumerate(candidates, start=1):
            steps = " | ".join(item.get("reasoning_steps") or [])
            supporting_ids = ", ".join(item.get("supporting_caption_frame_ids") or [])
            lines.append(
                f"{index}. task={item.get('task')}; axis={item.get('reasoning_axis')}; "
                f"scope={item.get('reasoning_scope')}; "
                f"question={item.get('question')}; answer={item.get('answer')}; "
                f"supporting_caption_frame_ids=[{supporting_ids}]; "
                f"evidence_summary={item.get('evidence_summary')}; reasoning_steps={steps}"
            )
        return "\n".join(lines)

    @staticmethod
    def _core_frame_id_for_caption_frame_id(caption_frame_id: str) -> str:
        suffix = str(caption_frame_id or "").rsplit("_", 1)[-1]
        if suffix.isdigit():
            return f"core_{int(suffix):06d}"
        normalized = "".join(
            char.lower() if char.isalnum() else "_"
            for char in str(caption_frame_id or "").strip()
        ).strip("_")
        if not normalized:
            raise ValueError("caption_frame_id cannot be converted to core_frame_id.")
        return f"core_{normalized}"

    def _evidence_frames_for_supporting_caption_ids(
        self,
        group: dict[str, Any],
        supporting_caption_frame_ids: list[str],
    ) -> list[dict[str, Any]]:
        frames_by_caption_id = {
            frame["caption_frame_id"]: frame
            for frame in group.get("frames") or []
        }
        evidence_frames = []
        for caption_frame_id in supporting_caption_frame_ids:
            frame = frames_by_caption_id[caption_frame_id]
            evidence_frames.append(
                {
                    "core_frame_id": self._core_frame_id_for_caption_frame_id(
                        caption_frame_id
                    ),
                    "caption_frame_id": caption_frame_id,
                    "source_sample_id": str(frame.get("source_sample_id") or ""),
                    "segment_id": str(frame.get("segment_id") or ""),
                    "frame_path": str(frame.get("frame_path") or ""),
                    "timestamp_sec": frame.get("timestamp_sec"),
                    "frame_index": frame.get("frame_index"),
                    "caption": str(frame.get("caption") or ""),
                }
            )
        return evidence_frames

    def _assigned_tasks_for_group(self, group_index: int) -> list[str]:
        if self.required_task_slots:
            start = group_index * self.qa_per_caption_group * self.qa_candidate_multiplier
            return [
                self.required_task_slots[(start + offset) % len(self.required_task_slots)]
                for offset in range(self.qa_per_caption_group * self.qa_candidate_multiplier)
            ]
        start = group_index * self.qa_per_caption_group * self.qa_candidate_multiplier
        return [
            VIDEOESPRESSO_TASK_SCHEDULE[(start + offset) % len(VIDEOESPRESSO_TASK_SCHEDULE)]
            for offset in range(self.qa_per_caption_group * self.qa_candidate_multiplier)
        ]

    def _assigned_reasoning_axes_for_group(self, group_index: int) -> list[str | None]:
        slot_count = self.qa_per_caption_group * self.qa_candidate_multiplier
        if not self.required_reasoning_axis_slots:
            return [None for _ in range(slot_count)]
        start = group_index * slot_count
        return [
            self.required_reasoning_axis_slots[
                (start + offset) % len(self.required_reasoning_axis_slots)
            ]
            for offset in range(slot_count)
        ]

    def _assigned_reasoning_scopes_for_group(
        self,
        group_index: int,
        frame_count: int,
    ) -> list[str]:
        slot_count = self.qa_per_caption_group * self.qa_candidate_multiplier
        if frame_count < self.global_min_frames or self.global_reasoning_ratio <= 0.0:
            return [LOCAL_REASONING_SCOPE] * slot_count
        global_before = round(group_index * slot_count * self.global_reasoning_ratio)
        global_through_group = round(
            (group_index + 1) * slot_count * self.global_reasoning_ratio
        )
        global_count = min(
            slot_count,
            max(1, global_through_group - global_before),
        )
        start = global_before % slot_count
        global_indices = {
            (start + offset) % slot_count for offset in range(global_count)
        }
        return [
            GLOBAL_REASONING_SCOPE if index in global_indices else LOCAL_REASONING_SCOPE
            for index in range(slot_count)
        ]

    @staticmethod
    def _format_assigned_task_slot(
        index: int,
        task: str,
        required_axis: str | None,
        reasoning_scope: str,
    ) -> str:
        allowed_axes = ", ".join(
            axis
            for axis in VIDEOESPRESSO_REASONING_AXES
            if axis in VIDEOESPRESSO_TASK_REASONING_AXES.get(task, set())
        )
        line = (
            f"{index}. task={task}; reasoning_scope={reasoning_scope}; "
            f"allowed_reasoning_axes={allowed_axes}"
        )
        if required_axis:
            line = f"{line}; required_reasoning_axis={required_axis}"
        return line

    @staticmethod
    def _normalize_required_task_slots(raw_tasks: Any) -> list[str]:
        if raw_tasks is None:
            return []
        values = [raw_tasks] if isinstance(raw_tasks, str) else list(raw_tasks)
        tasks = []
        for value in values:
            task = canonicalize_videoespresso_task(value)
            if not task:
                continue
            if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                raise ValueError(f"Unknown required_task_slots task: {task!r}.")
            tasks.append(task)
        return unique_preserve_order(tasks)

    @staticmethod
    def _normalize_required_reasoning_axis_slots(raw_axes: Any) -> list[str]:
        if raw_axes is None:
            return []
        values = [raw_axes] if isinstance(raw_axes, str) else list(raw_axes)
        axes = []
        for value in values:
            axis = str(value or "").strip()
            if not axis:
                continue
            if axis not in VIDEOESPRESSO_REASONING_AXES:
                raise ValueError(f"Unknown required_reasoning_axis_slots axis: {axis!r}.")
            axes.append(axis)
        return axes

    @staticmethod
    def _validate_compact_schema(compact: dict[str, Any]) -> None:
        allowed_keys = {"schema_version", "video", "generation", "counts", "caption_groups", "qa_items"}
        if set(compact) != allowed_keys:
            raise ValueError(
                "VideoEspresso Step 2 compact schema must contain only "
                "schema_version, video, generation, counts, caption_groups, qa_items."
            )
        for item in compact.get("qa_items") or []:
            if "qae_triplets" in item:
                raise ValueError("VideoEspresso Step 2 QA item leaked qae_triplets.")
            source_core_frame_ids = [
                str(frame_id)
                for frame_id in item.get("source_core_frame_ids") or []
                if str(frame_id)
            ]
            evidence_frames = [
                frame
                for frame in item.get("evidence_frames") or []
                if isinstance(frame, dict)
            ]
            if len(source_core_frame_ids) < 2:
                raise ValueError(
                    "VideoEspresso Step 2 QA item requires at least 2 "
                    "source_core_frame_ids."
                )
            evidence_ids = {
                str(frame.get("core_frame_id") or "")
                for frame in evidence_frames
                if str(frame.get("core_frame_id") or "")
            }
            missing_ids = [
                frame_id for frame_id in source_core_frame_ids if frame_id not in evidence_ids
            ]
            if missing_ids:
                raise ValueError(
                    "VideoEspresso Step 2 evidence_frames must cover "
                    f"source_core_frame_ids: {missing_ids}"
                )


__all__ = [
    "GLOBAL_REASONING_SCOPE",
    "LOCAL_REASONING_SCOPE",
    "VIDEOESPRESSO_CAPTION_GROUP_QA_PROMPT",
    "VIDEOESPRESSO_QA_COMPACT_SCHEMA_VERSION",
    "VIDEOESPRESSO_QA_FILTER_PROMPT",
    "VIDEOESPRESSO_REASONING_SCOPES",
    "VideoEspressoQaGenerationFilteringOperation",
]

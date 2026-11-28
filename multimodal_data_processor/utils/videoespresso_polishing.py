from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence


IDENTITY_FIELDS = ("id", "qa_id", "sample_id")
HARD_REJECT_ISSUE_CODES = {
    "answer_leakage",
    "caption_ocr_conflict_as_fact",
    "cause_disclosed_in_question",
    "invented_identity_or_relationship",
    "leading_question",
    "meta_audit_language",
    "missing_spatial_grounding",
    "meta_evidence_language",
    "meta_reasoning_question",
    "offscreen_event_as_fact",
    "shallow_question",
    "task_evidence_mismatch",
    "unsupported_causal_claim",
    "weak_causal_evidence",
}
META_EVIDENCE_PATTERN = re.compile(
    r"\bcore_\d+\b|\bcaption(?:s)?\s*\d+\b|\bcaption_frame\b",
    re.IGNORECASE,
)
META_REASONING_QUESTION_PATTERN = re.compile(
    r"\b(?:video evidence|footage evidence)\b|"
    r"\b(?:video|footage|evidence)\s+(?:support|establish|prove)\b|"
    r"\bhow strongly can (?:we|this) (?:connect|link)\b|"
    r"\bwhat can be directly inferred\b",
    re.IGNORECASE,
)
LEADING_QUESTION_PATTERN = re.compile(
    r"\bor\s+(?:(?:is|was|does|did|are|were)\s+(?:(?:it|this|that)\s+)?)?"
    r"(?:merely|only)\b|"
    r"\b(?:rather than|instead of)\s+(?:merely|only|just)\s+"
    r"(?:a\s+)?(?:sequence|coincidence|happening|occurring)\b",
    re.IGNORECASE,
)
ANSWER_LEAKAGE_PATTERN = re.compile(
    r"\b(?:only|merely)\s+(?:a\s+)?temporal sequence\b|"
    r"\brather than\s+(?:just\s+)?(?:happening|occurring|appearing)\b|"
    r"\bnot\s+(?:a\s+)?(?:definite|direct|proven)\s+cause\b",
    re.IGNORECASE,
)
CAUSE_DISCLOSED_IN_QUESTION_PATTERN = re.compile(
    r"\bwhy\b.{1,140}\bimportant\b.{1,140}\b(?:for|to)\b.{1,160}[?]?\s*$|"
    r"\bwhy\b.{0,140}\b(?:must|need(?:s|ed)?\s+to)\b.{0,140}"
    r"\b(?:to\s+achieve|so\s+that|in\s+order\s+to|ensure|allow|enable|prevent|produce|result)\b|"
    r"\bwhy\b.{1,160}\b(?:before|after)\b.{1,160}[?]?\s*$|"
    r"\b(?:why|how)\b.{0,120}\b(?:cause|causes|caused|make|makes|made|prompt|prompts|prompted|"
    r"lead(?:s|ing)?\s+to|result(?:s|ing)?\s+in|allow|allows|allowed|enable|enables|enabled|"
    r"ensure|ensures|ensured|prevent|prevents|prevented|affect|affects|affected|influence|influences|influenced)\b"
    r".{1,160}[?]?\s*$",
    re.IGNORECASE,
)
META_AUDIT_RESPONSE_PATTERN = re.compile(
    r"\b(?:video|footage|frames?|evidence|scene)\s+"
    r"(?:does\s+not|doesn't|cannot|can't|fails?\s+to)\s+"
    r"(?:show|establish|confirm|prove|determine|support)\b|"
    r"\b(?:cannot|can't|could\s+not|couldn't)\s+(?:be\s+)?"
    r"(?:confirmed|determined|established|proven|inferred)\b|"
    r"\b(?:only|merely)\s+(?:a\s+)?(?:correlation|temporal\s+sequence)\b|"
    r"\b(?:correlation|correlational)\b|"
    r"\bnot\s+(?:causation|causal|confirmed|established|proven)\b|"
    r"\bno\s+(?:visible|direct|clear|specific|exact)\s+"
    r"(?:cause|trigger|mechanism|link|connection|action|event|reason|moment)\b",
    re.IGNORECASE,
)


def detect_question_style_issues(question: str) -> set[str]:
    normalized = str(question or "").strip()
    issues: set[str] = set()
    if META_REASONING_QUESTION_PATTERN.search(normalized):
        issues.add("meta_reasoning_question")
    if LEADING_QUESTION_PATTERN.search(normalized):
        issues.add("leading_question")
    if ANSWER_LEAKAGE_PATTERN.search(normalized):
        issues.add("answer_leakage")
    if CAUSE_DISCLOSED_IN_QUESTION_PATTERN.search(normalized):
        issues.add("cause_disclosed_in_question")
    return issues


def detect_response_style_issues(text: str) -> set[str]:
    if META_AUDIT_RESPONSE_PATTERN.search(str(text or "").strip()):
        return {"meta_audit_language"}
    return set()


CAUSAL_LEAKAGE_AUDIT_FIELDS = {
    "cause_or_operation_stated",
    "effect_or_outcome_stated",
    "causal_relation_presupposed",
    "answerable_without_video",
    "requires_rewrite",
    "reason",
}


def validate_causal_leakage_audit(payload: Mapping[str, Any]) -> dict[str, Any]:
    if set(payload) != CAUSAL_LEAKAGE_AUDIT_FIELDS:
        raise ValueError("causal leakage audit fields must match the exact schema")
    boolean_fields = CAUSAL_LEAKAGE_AUDIT_FIELDS - {"reason"}
    if any(type(payload[field]) is not bool for field in boolean_fields):
        raise ValueError("causal leakage audit verdict fields must be booleans")
    reason = str(payload["reason"] or "").strip()
    if not reason:
        raise ValueError("causal leakage audit reason must be non-empty")
    expected_rewrite = bool(
        payload["answerable_without_video"]
        or (
            payload["cause_or_operation_stated"]
            and payload["effect_or_outcome_stated"]
            and payload["causal_relation_presupposed"]
        )
    )
    if payload["requires_rewrite"] is not expected_rewrite:
        raise ValueError("requires_rewrite is inconsistent with the audit fields")
    return {**dict(payload), "reason": reason}


def build_causal_leakage_audit_prompt(
    *, question: str, answer: str, evidence: Sequence[str]
) -> str:
    return (
        "Audit whether this VideoVQA question leaks its causal/process answer. "
        "Judge the question wording, using the answer only to identify propositions that may "
        "already be disclosed. A valid question states at most one of the cause/operation and "
        "the effect/outcome, and requires the supplied video evidence. Mark "
        "answerable_without_video=true when a generic commonsense sentence can answer the "
        "question without distinguishing the supplied moments. Set requires_rewrite=true "
        "exactly when answerable_without_video is true, or when the question states the cause, "
        "states the effect, and presupposes their causal relation. Return strict JSON with "
        "exactly: cause_or_operation_stated, effect_or_outcome_stated, "
        "causal_relation_presupposed, answerable_without_video, requires_rewrite, reason.\n"
        + json.dumps(
            {
                "question": str(question or "").strip(),
                "reference_answer": str(answer or "").strip(),
                "ordered_video_evidence": [str(item).strip() for item in evidence if str(item).strip()],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


TASK_COMPATIBILITY = {
    "Behavior Analysis": ("Emotion Analysis", "Interaction Analysis"),
    "Contextual Analysis": ("Situation Analysis", "Theme Analysis"),
    "Cooking Process": ("Preparation Steps",),
    "Emotion Analysis": ("Behavior Analysis", "Interaction Analysis"),
    "Event Dynamic": ("Narrative Analysis", "Situation Analysis"),
    "Interaction Analysis": ("Behavior Analysis", "Emotion Analysis"),
    "Narrative Analysis": ("Event Dynamic", "Situation Analysis"),
    "Preparation Steps": ("Cooking Process",),
    "Situation Analysis": ("Contextual Analysis", "Narrative Analysis"),
    "Theme Analysis": ("Contextual Analysis", "Situation Analysis"),
}


def compute_integer_task_quotas(
    task_counts: Mapping[str, int],
    *,
    total: int,
) -> dict[str, int]:
    """Scale task counts to an exact total with the largest-remainder method."""
    if total < 0:
        raise ValueError("total must be non-negative")
    normalized = {
        str(task): int(count)
        for task, count in task_counts.items()
        if str(task).strip() and int(count) > 0
    }
    source_total = sum(normalized.values())
    if source_total <= 0:
        if total == 0:
            return {}
        raise ValueError("task_counts must contain at least one positive count")

    exact = {
        task: total * count / source_total
        for task, count in normalized.items()
    }
    quotas = {task: math.floor(value) for task, value in exact.items()}
    remainder = total - sum(quotas.values())
    ranked = sorted(
        normalized,
        key=lambda task: (-(exact[task] - quotas[task]), task),
    )
    for task in ranked[:remainder]:
        quotas[task] += 1
    return dict(sorted(quotas.items()))


def _identity_for_row(row: Mapping[str, Any]) -> dict[str, str]:
    video = row.get("video") if isinstance(row.get("video"), Mapping) else {}
    return {
        "id": str(row.get("id") or ""),
        "qa_id": str(row.get("qa_id") or ""),
        "sample_id": str(row.get("sample_id") or ""),
        "video_id": str(video.get("id") or ""),
        "video_path": str(video.get("video_path") or ""),
    }


def build_identity_lock(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ordered_ids = [str(row.get("id") or "") for row in rows]
    if any(not row_id for row_id in ordered_ids):
        raise ValueError("identity lock requires every row to have a non-empty id")
    if len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("identity lock requires unique ids")
    return {
        "count": len(rows),
        "ordered_ids": ordered_ids,
        "rows": {str(row["id"]): _identity_for_row(row) for row in rows},
    }


def validate_identity_lock(
    identity_lock: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    actual_ids = [str(row.get("id") or "") for row in rows]
    expected_ids = [str(row_id) for row_id in identity_lock.get("ordered_ids") or []]
    if actual_ids != expected_ids:
        raise ValueError("identity mismatch: output ids or ordering changed")
    if len(rows) != int(identity_lock.get("count") or 0):
        raise ValueError("identity mismatch: output row count changed")
    expected_rows = identity_lock.get("rows") or {}
    for row in rows:
        row_id = str(row.get("id") or "")
        if _identity_for_row(row) != expected_rows.get(row_id):
            raise ValueError(f"identity mismatch for {row_id}")


def assign_evidence_supported_tasks(
    rows: Sequence[Mapping[str, Any]],
    candidates_by_id: Mapping[str, Sequence[str]],
    quotas: Mapping[str, int],
) -> dict[str, str]:
    """Maximize quota fulfillment without assigning unsupported tasks."""
    normalized_quotas = {
        str(task): max(0, int(count)) for task, count in quotas.items()
    }
    task_names = sorted(normalized_quotas)
    task_index = {task: index for index, task in enumerate(task_names)}
    row_candidates: list[list[str]] = []
    for row in rows:
        row_id = str(row.get("id") or "")
        candidates = [
            str(task)
            for task in candidates_by_id.get(row_id, ())
            if str(task).strip()
        ]
        if not candidates:
            raise ValueError(f"No evidence-supported task candidates for {row_id}")
        row_candidates.append(list(dict.fromkeys(candidates)))

    node_count = 2 + len(rows) + len(task_names)
    source = node_count - 2
    sink = node_count - 1
    graph: list[list[list[int]]] = [[] for _ in range(node_count)]

    def add_edge(start: int, end: int, capacity: int) -> None:
        graph[start].append([end, capacity, len(graph[end])])
        graph[end].append([start, 0, len(graph[start]) - 1])

    for row_index in range(len(rows)):
        add_edge(source, row_index, 1)
        for task in row_candidates[row_index]:
            if task in task_index and normalized_quotas[task] > 0:
                add_edge(row_index, len(rows) + task_index[task], 1)
    for task, index in task_index.items():
        add_edge(len(rows) + index, sink, normalized_quotas[task])

    while True:
        levels = [-1] * node_count
        levels[source] = 0
        queue = [source]
        for node in queue:
            for target, capacity, _ in graph[node]:
                if capacity > 0 and levels[target] < 0:
                    levels[target] = levels[node] + 1
                    queue.append(target)
        if levels[sink] < 0:
            break
        cursors = [0] * node_count

        def send(node: int, available: int) -> int:
            if node == sink:
                return available
            while cursors[node] < len(graph[node]):
                edge = graph[node][cursors[node]]
                target, capacity, reverse_index = edge
                if capacity > 0 and levels[target] == levels[node] + 1:
                    pushed = send(target, min(available, capacity))
                    if pushed:
                        edge[1] -= pushed
                        graph[target][reverse_index][1] += pushed
                        return pushed
                cursors[node] += 1
            return 0

        while send(source, len(rows)):
            pass

    assignments: dict[str, str] = {}
    assigned_counts: Counter[str] = Counter()
    for row_index, row in enumerate(rows):
        for target, capacity, _ in graph[row_index]:
            task_offset = target - len(rows)
            if 0 <= task_offset < len(task_names) and capacity == 0:
                task = task_names[task_offset]
                assignments[str(row.get("id") or "")] = task
                assigned_counts[task] += 1
                break

    for row_index, row in enumerate(rows):
        row_id = str(row.get("id") or "")
        if row_id in assignments:
            continue
        candidates = row_candidates[row_index]
        task = min(
            candidates,
            key=lambda candidate: (
                assigned_counts[candidate] - normalized_quotas.get(candidate, 0),
                candidates.index(candidate),
            ),
        )
        assignments[row_id] = task
        assigned_counts[task] += 1
    return assignments


def expand_compatible_task_candidates(tasks: Iterable[str]) -> list[str]:
    expanded: list[str] = []
    for raw_task in tasks:
        task = str(raw_task).strip()
        if not task:
            continue
        for candidate in (task, *TASK_COMPATIBILITY.get(task, ())):
            if candidate not in expanded:
                expanded.append(candidate)
    return expanded


def classify_polish_action(
    row: Mapping[str, Any],
    *,
    issue_codes: Iterable[str] = (),
) -> str:
    normalized_issues = {str(issue) for issue in issue_codes if str(issue)}
    if normalized_issues & HARD_REJECT_ISSUE_CODES:
        return "regenerate"
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    steps = [step for step in row.get("reasoning_steps") or [] if str(step).strip()]
    frames = [
        frame for frame in row.get("evidence_frames") or [] if isinstance(frame, Mapping)
    ]
    if (
        len(question) < 100
        or len(answer.split()) < 45
        or len(steps) < 3
        or len(frames) < 2
        or not str(row.get("reasoning_scope") or "").strip()
    ):
        return "rewrite"
    return "polish"


def _append_unique_dict(items: list[dict[str, Any]], value: Mapping[str, Any]) -> None:
    normalized = dict(value)
    if normalized not in items:
        items.append(copy.deepcopy(normalized))


def build_video_evidence_index(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            raise ValueError("Evidence index requires sample_id on every row")
        entry = index.setdefault(
            sample_id,
            {
                "frames": {},
                "spatial_annotations": [],
                "temporal_annotations": [],
            },
        )
        for frame in row.get("evidence_frames") or []:
            if not isinstance(frame, Mapping):
                continue
            frame_id = str(frame.get("core_frame_id") or "")
            if frame_id and frame_id not in entry["frames"]:
                entry["frames"][frame_id] = copy.deepcopy(dict(frame))
        multimodal = row.get("multimodal_cot")
        if not isinstance(multimodal, Mapping):
            continue
        for annotation in multimodal.get("spatial_annotations") or []:
            if isinstance(annotation, Mapping):
                _append_unique_dict(entry["spatial_annotations"], annotation)
        for annotation in multimodal.get("temporal_annotations") or []:
            if isinstance(annotation, Mapping):
                _append_unique_dict(entry["temporal_annotations"], annotation)
    return index


def materialize_multimodal_cot(
    video_evidence: Mapping[str, Any],
    source_core_frame_ids: Sequence[str],
    *,
    evidence_summary: str,
) -> dict[str, Any]:
    selected_ids = {str(frame_id) for frame_id in source_core_frame_ids if str(frame_id)}
    frames = video_evidence.get("frames") or {}
    selected_captions = []
    for frame_id in source_core_frame_ids:
        frame = frames.get(str(frame_id)) if isinstance(frames, Mapping) else None
        if not isinstance(frame, Mapping):
            continue
        selected_captions.append(
            {
                "caption_frame_id": str(frame.get("caption_frame_id") or ""),
                "core_frame_id": str(frame_id),
                "caption": str(frame.get("caption") or ""),
                "reason": "Selected as ordered evidence for the polished QA.",
            }
        )
    return {
        "text_evidence": {
            "selected_core_captions": selected_captions,
            "key_items": [],
            "evidence": str(evidence_summary).strip(),
        },
        "spatial_annotations": [
            copy.deepcopy(dict(item))
            for item in video_evidence.get("spatial_annotations") or []
            if isinstance(item, Mapping)
            and str(item.get("core_frame_id") or "") in selected_ids
        ],
        "temporal_annotations": [
            copy.deepcopy(dict(item))
            for item in video_evidence.get("temporal_annotations") or []
            if isinstance(item, Mapping)
            and str(item.get("matched_core_frame_id") or "") in selected_ids
        ],
    }


def merge_polished_row(
    original: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    attempt: int,
    evidence_pool: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply generated QA fields while preserving the original record identity."""
    merged = copy.deepcopy(dict(original))
    allowed_fields = (
        "task",
        "reasoning_axis",
        "reasoning_scope",
        "question",
        "answer",
        "reasoning_steps",
        "evidence_summary",
        "source_core_frame_ids",
    )
    for field in allowed_fields:
        if field in payload:
            merged[field] = copy.deepcopy(payload[field])

    pool = list(evidence_pool or original.get("evidence_frames") or [])
    evidence_by_id = {
        str(frame.get("core_frame_id") or ""): copy.deepcopy(dict(frame))
        for frame in pool
        if isinstance(frame, Mapping) and str(frame.get("core_frame_id") or "")
    }
    selected_ids = [
        str(frame_id)
        for frame_id in merged.get("source_core_frame_ids") or []
        if str(frame_id)
    ]
    merged["evidence_frames"] = [
        evidence_by_id[frame_id]
        for frame_id in selected_ids
        if frame_id in evidence_by_id
    ]
    merged["polishing"] = {
        "version": "evidence_constrained_v1",
        "attempt": int(attempt),
    }
    return merged


def _collect_multimodal_issue_codes(row: Mapping[str, Any]) -> set[str]:
    quality = row.get("multimodal_cot_quality")
    if isinstance(quality, Mapping):
        return {str(issue) for issue in quality.get("issues") or [] if str(issue)}
    return set()


def validate_polished_row(
    original: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    semantic_issue_codes: Iterable[str] = (),
) -> list[str]:
    issues = {
        str(issue)
        for issue in semantic_issue_codes
        if str(issue) in HARD_REJECT_ISSUE_CODES
    }
    if _identity_for_row(original) != _identity_for_row(candidate):
        issues.add("identity_mismatch")

    question = str(candidate.get("question") or "").strip()
    answer = str(candidate.get("answer") or "").strip()
    reasoning_steps = [
        str(step).strip()
        for step in candidate.get("reasoning_steps") or []
        if str(step).strip()
    ]
    evidence_summary = str(candidate.get("evidence_summary") or "").strip()
    source_ids = [
        str(frame_id)
        for frame_id in candidate.get("source_core_frame_ids") or []
        if str(frame_id)
    ]
    evidence_ids = {
        str(frame.get("core_frame_id") or "")
        for frame in candidate.get("evidence_frames") or []
        if isinstance(frame, Mapping) and str(frame.get("core_frame_id") or "")
    }
    if not question or not answer:
        issues.add("missing_question_or_answer")
    issues.update(detect_question_style_issues(question))
    if META_EVIDENCE_PATTERN.search(f"{question}\n{answer}"):
        issues.add("meta_evidence_language")
    response_text = "\n".join([answer, *reasoning_steps, evidence_summary])
    issues.update(detect_response_style_issues(response_text))
    if len(source_ids) < 2:
        issues.add("single_frame_reasoning")
    if set(source_ids) - evidence_ids:
        issues.add("evidence_frame_coverage_gap")
    if len(reasoning_steps) < 2:
        issues.add("too_few_reasoning_steps")
    if str(candidate.get("reasoning_scope") or "") == "global_reasoning":
        if len(source_ids) < 3:
            issues.add("global_reasoning_too_few_frames")
        if len(reasoning_steps) < 3:
            issues.add("global_reasoning_too_few_steps")
        if len(answer.split()) < 45:
            issues.add("global_answer_too_short")
    issues.update(_collect_multimodal_issue_codes(candidate) & HARD_REJECT_ISSUE_CODES)
    return sorted(issues)

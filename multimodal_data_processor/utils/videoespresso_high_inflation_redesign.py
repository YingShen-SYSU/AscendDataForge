from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from multimodal_data_processor.utils.videoespresso_polishing import (
    detect_question_style_issues,
    detect_response_style_issues,
)


TARGET_TASKS = {
    "Theme Analysis",
    "Role Analysis",
    "Interaction Analysis",
    "Cooking Process",
}

IDENTITY_FIELDS = ("id", "qa_id", "sample_id", "task")

ROLE_TITLE_PATTERN = re.compile(
    r"\b(?:chef|cook|firefighter|police(?:\s+officer)?|doctor|nurse|teacher|"
    r"driver|mechanic|waiter|server|cashier|pilot|farmer|guard|worker|"
    r"musician|performer|coach|referee)\b",
    re.IGNORECASE,
)
THEME_SUMMARY_PATTERN = re.compile(
    r"\bwhat\s+(?:is|was)\s+(?:the\s+)?(?:main\s+)?theme\b|"
    r"\bwhat\s+theme\b|\bsummar(?:y|ize)\b",
    re.IGNORECASE,
)
INTERACTION_OUTCOME_PATTERN = re.compile(
    r"\b(?:make|makes|made|cause|causes|caused|prompt|prompts|prompted)\b"
    r".{0,80}\b(?:leave|run|stop|fall|drop|move|turn|retreat|apologize|help)\b",
    re.IGNORECASE,
)
COOKING_LIST_PATTERN = re.compile(
    r"\bwhat\s+(?:cooking\s+)?steps?\b.{0,50}\b(?:shown|performed|followed)\b|"
    r"\b(?:describe|list)\b.{0,30}\bsteps?\b|"
    r"\bwhat\s+(?:is|was)\s+the\s+order\s+of\b|"
    r"\bin\s+what\s+order\b",
    re.IGNORECASE,
)
COOKING_INFERENCE_PATTERN = re.compile(
    r"\bwhy\b|"
    r"\bhow\b.{0,100}\b(?:prepare|enable|affect|change|transform|prevent|ensure|matter)\w*\b|"
    r"\bwhat\b.{0,80}\b(?:must|need(?:s|ed)?\s+to)\b.{0,80}\bbefore\b|"
    r"\bwhat\s+would\s+happen\b|"
    r"\bwhich\b.{0,80}\b(?:prerequisite|necessary|required)\b",
    re.IGNORECASE,
)

TASK_INSTRUCTIONS = {
    "Theme Analysis": (
        "Ask for a broader idea that must be inferred from a progression, repeated "
        "behavior, or contrast across at least two moments. Do not ask for a direct summary."
    ),
    "Role Analysis": (
        "Ask the viewer to infer responsibility from duties, sustained actions, or relationships. "
        "Do not reveal the role title or make clothing the decisive clue."
    ),
    "Interaction Analysis": (
        "Ask how an interaction changes a later response or relationship. Withhold the outcome "
        "and the inferred conclusion from the question."
    ),
    "Cooking Process": (
        "Ask the viewer to infer one missing side of a process relation from at least two moments. "
        "The question may state the observed result and ask for the earlier operation, or state an "
        "operation and ask for its later visible consequence, but it must never state both and ask "
        "for a generic explanation. Do not use constructions such as 'why must X happen to achieve "
        "Y', 'why is X done before Y', or 'how does X cause/enable/ensure Y'. Do not ask merely for "
        "a list of actions or their order, and do not ask a question answerable from cooking common "
        "knowledge without the video."
    ),
}


def _normalize(text: Any) -> str:
    return " ".join(re.findall(r"[\w]+", str(text or "").casefold()))


def _has_answer_phrase_in_question(question: str, answer: str) -> bool:
    question_tokens = _normalize(question).split()
    answer_tokens = _normalize(answer).split()
    if len(answer_tokens) < 6:
        return _normalize(answer) in _normalize(question)
    question_text = " ".join(question_tokens)
    return any(
        " ".join(answer_tokens[index : index + 6]) in question_text
        for index in range(len(answer_tokens) - 5)
    )


def select_target_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [row for row in rows if str(row.get("task") or "") in TARGET_TASKS]


def build_redesign_prompt(row: Mapping[str, Any]) -> str:
    task = str(row.get("task") or "")
    if task not in TARGET_TASKS:
        raise ValueError(f"Unsupported redesign task: {task!r}")
    evidence = [
        {
            "core_frame_id": frame.get("core_frame_id"),
            "timestamp_sec": frame.get("timestamp_sec"),
            "caption": frame.get("caption"),
        }
        for frame in row.get("evidence_frames") or []
        if isinstance(frame, Mapping)
    ]
    return (
        "Redesign one VideoVQA item to reduce shortcut difficulty while preserving evidence truth.\n"
        f"TASK-SPECIFIC RULE: {TASK_INSTRUCTIONS[task]}\n"
        "GLOBAL RULES:\n"
        "- Use at least two supplied temporal evidence points.\n"
        "- The question must not state the answer's conclusion.\n"
        "- For causal or process questions, state at most one of the cause/operation and the "
        "effect/outcome; the answer must infer the withheld side from the supplied evidence.\n"
        "- The answer must express evidence followed by a supported inference.\n"
        "- Do not discuss what the video proves, cannot confirm, or only shows.\n"
        "- Return strict JSON with question, answer, reasoning_steps, and source_core_frame_ids.\n"
        "ORIGINAL ITEM:\n"
        + json.dumps(
            {
                "id": row.get("id"),
                "task": task,
                "question": row.get("question"),
                "answer": row.get("answer"),
                "reasoning_steps": row.get("reasoning_steps"),
                "evidence": evidence,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def validate_redesigned_row(
    original: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> list[str]:
    issues: list[str] = []
    if any(candidate.get(field) != original.get(field) for field in IDENTITY_FIELDS):
        issues.append("identity_changed")
    if candidate.get("video") != original.get("video"):
        issues.append("identity_changed")

    question = str(candidate.get("question") or "").strip()
    answer = str(candidate.get("answer") or "").strip()
    reasoning_steps = candidate.get("reasoning_steps")
    if not question or not answer or not isinstance(reasoning_steps, list) or not reasoning_steps:
        issues.append("incomplete_qa_payload")

    if _normalize(question) == _normalize(original.get("question")):
        issues.append("question_not_materially_changed")

    allowed_frame_ids = {
        str(frame.get("core_frame_id") or "")
        for frame in original.get("evidence_frames") or []
        if isinstance(frame, Mapping) and frame.get("core_frame_id")
    }
    selected_frame_ids = [
        str(frame_id)
        for frame_id in candidate.get("source_core_frame_ids") or []
        if str(frame_id)
    ]
    if len(set(selected_frame_ids)) < 2 or set(selected_frame_ids) - allowed_frame_ids:
        issues.append("insufficient_temporal_evidence")

    if _has_answer_phrase_in_question(question, answer):
        issues.append("answer_leakage")
    issues.extend(sorted(detect_question_style_issues(question)))
    response_text = "\n".join([answer, *(str(step) for step in reasoning_steps or [])])
    issues.extend(sorted(detect_response_style_issues(response_text)))

    task = str(candidate.get("task") or "")
    if task == "Theme Analysis" and THEME_SUMMARY_PATTERN.search(question):
        issues.append("shallow_theme_question")
    if task == "Role Analysis" and ROLE_TITLE_PATTERN.search(question):
        issues.append("role_disclosed_in_question")
    if task == "Interaction Analysis" and INTERACTION_OUTCOME_PATTERN.search(question):
        issues.append("interaction_outcome_disclosed")
    if task == "Cooking Process" and COOKING_LIST_PATTERN.search(question):
        issues.append("list_only_cooking_question")
    if task == "Cooking Process" and not COOKING_INFERENCE_PATTERN.search(question):
        issues.append("shallow_cooking_question")
    return list(dict.fromkeys(issues))


def merge_redesigned_rows(
    originals: Sequence[Mapping[str, Any]],
    replacements: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    target_ids = {str(row.get("id") or "") for row in select_target_rows(originals)}
    replacement_ids = {str(row_id) for row_id in replacements}
    if replacement_ids != target_ids:
        raise ValueError(
            f"Replacement IDs must exactly match target IDs: expected={len(target_ids)}, "
            f"actual={len(replacement_ids)}"
        )
    merged: list[dict[str, Any]] = []
    for original in originals:
        row_id = str(original.get("id") or "")
        if row_id not in target_ids:
            merged.append(copy.deepcopy(dict(original)))
            continue
        candidate = replacements[row_id]
        issues = validate_redesigned_row(original, candidate)
        if issues:
            raise ValueError(f"Invalid redesign for {row_id}: {issues}")
        merged.append(copy.deepcopy(dict(candidate)))
    return merged

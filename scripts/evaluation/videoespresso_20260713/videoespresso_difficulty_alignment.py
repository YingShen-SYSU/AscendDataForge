"""Contracts for aligning synthetic VideoEspresso QA difficulty to the official set."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


OFFICIAL_TASKS = (
    "Causal Analysis",
    "Event Dynamic Analysis",
    "Contextual Analysis",
    "Cooking Process",
    "Preparation Steps / Ingredient Analysis",
    "Emotion Analysis",
    "Behavior Analysis",
    "Influence Analysis",
    "Interaction Analysis",
    "Narrative Analysis",
    "Role Analysis",
    "Situation Analysis",
    "Theme Analysis",
    "Traffic Analysis",
)

TASK_ALIASES = {
    "Event Dynamic": "Event Dynamic Analysis",
    "Preparation Steps": "Preparation Steps / Ingredient Analysis",
    "Ingredient Analysis": "Preparation Steps / Ingredient Analysis",
}

META_PATTERNS = (
    r"only (?:shows|confirms)",
    r"only the co-occurrence",
    r"cannot (?:confirm|establish)",
    r"can't (?:confirm|establish)",
    r"不能(?:确认|建立)",
    r"只能(?:看出|确认)",
)

CAUSAL_MARKERS = (
    " causes ",
    " caused ",
    " because ",
    " leading to ",
    " results in ",
    "导致",
    "致使",
    "因此",
    "所以",
)

GENERATOR_VERSION = "codex_direct_generation_v1"


def _timestamp_from_core_frame_path(path: str) -> float | None:
    match = re.search(r"_keyframe_(\d+)-(\d+)-(\d+)-(\d+)\.[^.]+$", path)
    if not match:
        return None
    hours, minutes, seconds, milliseconds = (int(value) for value in match.groups())
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def canonical_task(value: object) -> str:
    raw = str(value or "").strip()
    task = TASK_ALIASES.get(raw, raw)
    if task not in OFFICIAL_TASKS:
        raise ValueError(f"task outside official taxonomy: {value!r}")
    return task


def _row_correct(row: Mapping[str, object]) -> bool:
    if "correct" in row:
        return bool(row["correct"])
    if "semantic_correct" in row:
        return bool(row["semantic_correct"])
    raise ValueError("official judgment row lacks correct/semantic_correct")


def _mean(values: Sequence[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_official_profile(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[Mapping[str, object]]] = {task: [] for task in OFFICIAL_TASKS}
    for row in rows:
        grouped[canonical_task(row.get("task"))].append(row)
    missing = [task for task, task_rows in grouped.items() if not task_rows]
    if missing:
        raise ValueError(f"official judgments missing tasks: {missing}")
    total = sum(len(task_rows) for task_rows in grouped.values())
    correct = sum(_row_correct(row) for task_rows in grouped.values() for row in task_rows)
    return {
        "schema_version": "videoespresso_official_difficulty_profile_v1",
        "row_count": total,
        "official_overall_accuracy": correct / total,
        "tasks": {
            task: {
                "count": len(task_rows),
                "weight": len(task_rows) / total,
                "accuracy": sum(_row_correct(row) for row in task_rows) / len(task_rows),
                "question_chars_mean": _mean([len(str(row.get("question") or "")) for row in task_rows]),
                "answer_chars_mean": _mean(
                    [len(str(row.get("reference_answer") or row.get("answer") or "")) for row in task_rows]
                ),
            }
            for task, task_rows in grouped.items()
        },
    }


def build_evidence_packet(row: Mapping[str, object]) -> dict[str, object]:
    video = dict(row.get("video") or {})
    packet_id = str(video.get("id") or row.get("sample_id") or "").strip()
    if not packet_id:
        raise ValueError("source row lacks stable video identity")
    evidence_by_id: dict[str, dict[str, object]] = {}
    for frame in row.get("evidence_frames") or []:
        if not isinstance(frame, Mapping):
            continue
        evidence_id = str(frame.get("core_frame_id") or frame.get("evidence_id") or "").strip()
        if not evidence_id:
            continue
        evidence_by_id[evidence_id] = {
            "evidence_id": evidence_id,
            "timestamp_sec": float(frame.get("timestamp_sec") or 0.0),
            "caption": str(frame.get("caption") or "").strip(),
            "frame_path": str(frame.get("frame_path") or ""),
        }
    evidence = sorted(
        evidence_by_id.values(),
        key=lambda item: (float(item["timestamp_sec"]), str(item["evidence_id"])),
    )
    return {
        "schema_version": "videoespresso_codex_evidence_packet_v1",
        "packet_id": packet_id,
        "video": video,
        "evidence": evidence,
        "source_metadata": {
            "source": video.get("source"),
            "duration_sec": video.get("duration_sec"),
        },
    }


def build_evidence_packets(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    by_video: dict[str, dict[str, object]] = {}
    for row in rows:
        packet = build_evidence_packet(row)
        packet_id = str(packet["packet_id"])
        if packet_id not in by_video:
            by_video[packet_id] = packet
            continue
        current = by_video[packet_id]
        evidence = {
            str(item["evidence_id"]): dict(item)
            for item in [*(current.get("evidence") or []), *(packet.get("evidence") or [])]
        }
        current["evidence"] = sorted(
            evidence.values(),
            key=lambda item: (float(item["timestamp_sec"]), str(item["evidence_id"])),
        )
    return [by_video[packet_id] for packet_id in sorted(by_video)]


def build_compact_step1_packet(row: Mapping[str, object]) -> dict[str, object]:
    video = dict(row.get("video") or {})
    packet_id = str(video.get("id") or "").strip()
    if not packet_id:
        raise ValueError("compact step1 row lacks video.id")
    absolute_path = str(video.get("path") or "")
    marker = "/all_video/"
    if not video.get("relative_path") and marker in absolute_path:
        video["relative_path"] = f"all_video/{absolute_path.split(marker, 1)[1]}"
    evidence_by_id: dict[str, dict[str, object]] = {}
    for group in row.get("caption_groups") or []:
        if not isinstance(group, Mapping):
            continue
        for frame in group.get("frames") or []:
            if not isinstance(frame, Mapping):
                continue
            evidence_id = str(frame.get("caption_frame_id") or "").strip()
            caption = str(frame.get("caption") or "").strip()
            if not evidence_id or not caption:
                continue
            evidence_by_id[evidence_id] = {
                "evidence_id": evidence_id,
                "timestamp_sec": float(frame.get("timestamp_sec") or 0.0),
                "caption": caption,
                "frame_path": str(frame.get("frame_path") or ""),
            }
    evidence = sorted(
        evidence_by_id.values(),
        key=lambda item: (float(item["timestamp_sec"]), str(item["evidence_id"])),
    )
    if len(evidence) < 2:
        raise ValueError(f"compact step1 row has fewer than two captioned frames: {packet_id}")
    return {
        "schema_version": "videoespresso_codex_evidence_packet_v1",
        "packet_id": packet_id,
        "video": video,
        "evidence": evidence,
        "source_metadata": {
            "source": "step1_caption_groups_compact",
            "generation": dict(row.get("generation") or {}),
        },
    }


def build_official_evidence_packets(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Strip benchmark labels and QA text while retaining ordered frame descriptions."""
    grouped: dict[str, dict[str, object]] = {}
    frame_keys: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        video = dict(row.get("video") or {})
        relative_path = str(video.get("relative_path") or "").strip()
        if not relative_path:
            raise ValueError("official row lacks video.relative_path")
        if relative_path not in grouped:
            packet_hash = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]
            grouped[relative_path] = {
                "schema_version": "videoespresso_codex_official_frame_packet_v1",
                "packet_id": f"official_video_{packet_hash}",
                "video": {
                    key: video[key]
                    for key in ("path", "relative_path", "sha256", "media_audit", "media_origin")
                    if video.get(key) is not None
                },
                "source_metadata": {"source": row.get("source")},
                "evidence": [],
            }
            frame_keys[relative_path] = set()
        official = row.get("official") or {}
        paths = list(official.get("core_frames_paths") or [])
        captions = list(official.get("core_frames_captions") or [])
        if len(paths) != len(captions) or len(captions) < 2:
            raise ValueError(f"official core-frame contract failed for {relative_path}")
        for frame_path, caption in zip(paths, captions):
            key = (str(frame_path), str(caption).strip())
            if key in frame_keys[relative_path]:
                continue
            frame_keys[relative_path].add(key)
            grouped[relative_path]["evidence"].append(
                {
                    "frame_path": str(frame_path),
                    "caption": str(caption).strip(),
                    "timestamp_sec": _timestamp_from_core_frame_path(str(frame_path)),
                }
            )
    packets: list[dict[str, object]] = []
    for relative_path in sorted(grouped):
        packet = grouped[relative_path]
        evidence = list(packet["evidence"])
        evidence.sort(
            key=lambda item: (
                item["timestamp_sec"] is None,
                float(item["timestamp_sec"] or 0.0),
                str(item["frame_path"]),
            )
        )
        packet["evidence"] = [
            {
                **item,
                "evidence_id": f"official_frame_{index:06d}",
                "order_index": index,
            }
            for index, item in enumerate(evidence, start=1)
        ]
        packets.append(packet)
    return packets


def split_packets_by_video(
    packets: Sequence[Mapping[str, object]],
    *,
    seed: str,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, list[str]]:
    if len(ratios) != 3 or any(ratio <= 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("split ratios must be three positive values summing to one")
    buckets = {"development": [], "audit_1": [], "audit_2": []}
    first_cut = ratios[0]
    second_cut = ratios[0] + ratios[1]
    seen: set[str] = set()
    for packet in sorted(packets, key=lambda item: str(item["packet_id"])):
        packet_id = str(packet["packet_id"])
        if packet_id in seen:
            raise ValueError(f"duplicate packet_id: {packet_id}")
        seen.add(packet_id)
        digest = hashlib.sha256(f"{seed}:{packet_id}".encode("utf-8")).hexdigest()
        score = int(digest[:12], 16) / float(16**12)
        bucket = "development" if score < first_cut else "audit_1" if score < second_cut else "audit_2"
        buckets[bucket].append(packet_id)
    return buckets


def _significant_terms(value: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", value.lower())
    stop = {"the", "a", "an", "to", "of", "in", "is", "are", "do", "does", "why", "what"}
    return {word for word in words if word not in stop and len(word) > 1}


def _validate_level_three_contract(
    row: Mapping[str, object], packet_evidence_ids: set[str], question: str
) -> list[str]:
    issues: list[str] = []
    evidence_ids = {str(value) for value in row.get("evidence_ids") or []}
    if len(evidence_ids) < 3:
        issues.append("level_three_requires_three_evidence_ids")
    reasoning = row.get("reasoning_steps") or []
    if not isinstance(reasoning, list) or len(reasoning) < 3:
        issues.append("level_three_requires_three_reasoning_steps")

    bridge = str(row.get("inference_bridge") or "").strip()
    if not bridge:
        issues.append("missing_inference_bridge")
    else:
        bridge_terms = _significant_terms(bridge)
        question_terms = _significant_terms(question)
        if bridge_terms and len(bridge_terms & question_terms) / len(bridge_terms) >= 0.75:
            issues.append("inference_bridge_leaked_in_question")

    alternative = row.get("competing_explanation")
    if not isinstance(alternative, Mapping):
        issues.append("missing_competing_explanation")
    else:
        claim = str(alternative.get("claim") or "").strip()
        supported = {str(value) for value in alternative.get("supported_by_evidence_ids") or []}
        ruled_out = {str(value) for value in alternative.get("ruled_out_by_evidence_ids") or []}
        if (
            not claim
            or not supported
            or not ruled_out
            or not (supported | ruled_out).issubset(packet_evidence_ids)
            or not ruled_out.issubset(evidence_ids)
        ):
            issues.append("invalid_competing_explanation")
    return issues


def validate_generated_row(
    row: Mapping[str, object], packet: Mapping[str, object]
) -> list[str]:
    issues: list[str] = []
    try:
        task = canonical_task(row.get("task"))
    except ValueError:
        task = ""
        issues.append("unknown_task")
    if str(row.get("packet_id") or "") != str(packet.get("packet_id") or ""):
        issues.append("packet_id_mismatch")
    evidence_ids = [str(value) for value in row.get("evidence_ids") or []]
    packet_ids = {str(item.get("evidence_id")) for item in packet.get("evidence") or []}
    if len(set(evidence_ids)) < 2 or not set(evidence_ids).issubset(packet_ids):
        issues.append("invalid_evidence_ids")
    question = str(row.get("question") or "").strip()
    answer = str(row.get("answer") or "").strip()
    reasoning = row.get("reasoning_steps") or []
    if not question:
        issues.append("missing_question")
    if not answer:
        issues.append("missing_answer")
    if not isinstance(reasoning, list) or len(reasoning) < 2 or any(not str(step).strip() for step in reasoning):
        issues.append("insufficient_reasoning_steps")
    if any(re.search(pattern, answer, flags=re.IGNORECASE) for pattern in META_PATTERNS):
        issues.append("meta_answer")
    normalized_question = f" {question.lower()} "
    if task == "Causal Analysis" and any(marker in normalized_question for marker in CAUSAL_MARKERS):
        if _significant_terms(question) & _significant_terms(answer):
            issues.append("causal_conclusion_leakage")
    try:
        difficulty_level = int(row.get("difficulty_level") or 0)
    except (TypeError, ValueError):
        difficulty_level = 0
    if difficulty_level >= 3:
        issues.extend(_validate_level_three_contract(row, packet_ids, question))
    generator = row.get("generator") or {}
    if not isinstance(generator, Mapping) or generator.get("version") != GENERATOR_VERSION:
        issues.append("invalid_generator_provenance")
    return sorted(set(issues))


def validate_generated_batch(
    rows: Sequence[Mapping[str, object]], packets_by_id: Mapping[str, Mapping[str, object]]
) -> dict[str, object]:
    issues: dict[str, list[str]] = {}
    accepted: list[dict[str, object]] = []
    pairs: Counter[tuple[str, str]] = Counter()
    prepared: list[tuple[str, str, str, Mapping[str, object]]] = []
    seen_ids: Counter[str] = Counter(str(row.get("id") or "") for row in rows)
    for row in rows:
        row_id = str(row.get("id") or "")
        packet_id = str(row.get("packet_id") or "")
        try:
            task = canonical_task(row.get("task"))
        except ValueError:
            task = str(row.get("task") or "")
        pairs[(packet_id, task)] += 1
        prepared.append((row_id, packet_id, task, row))
    for row_id, packet_id, task, row in prepared:
        row_issues: list[str] = []
        if not row_id:
            row_issues.append("missing_id")
        elif seen_ids[row_id] > 1:
            row_issues.append("duplicate_id")
        packet = packets_by_id.get(packet_id)
        if packet is None:
            row_issues.append("unknown_packet")
        else:
            row_issues.extend(validate_generated_row(row, packet))
        if pairs[(packet_id, task)] > 1:
            row_issues.append("duplicate_video_task_pair")
        if row_issues:
            issues[row_id or f"row_{len(issues):06d}"] = sorted(set(row_issues))
        else:
            accepted.append(dict(row))
    return {
        "schema_version": "videoespresso_codex_batch_validation_v1",
        "accepted": accepted,
        "issues": issues,
        "accepted_count": len(accepted),
        "rejected_count": len(rows) - len(accepted),
        "task_counts": dict(sorted(Counter(canonical_task(row["task"]) for row in accepted).items())),
    }


def controller_action(synthetic_minus_official: float) -> str:
    if abs(synthetic_minus_official) <= 0.02:
        return "freeze"
    if synthetic_minus_official > 0.08:
        return "increase_two_levels"
    if synthetic_minus_official > 0.02:
        return "increase_one_level"
    return "clarify_without_leakage"


def official_weighted_accuracy(
    profile: Mapping[str, object], task_metrics: Mapping[str, Mapping[str, object]]
) -> float:
    profile_tasks = profile["tasks"]
    return sum(
        float(profile_tasks[task]["weight"]) * float(task_metrics[task]["accuracy"])
        for task in OFFICIAL_TASKS
    )


def evaluate_acceptance(
    profile: Mapping[str, object],
    audits: Sequence[Mapping[str, object]],
    *,
    tolerance: float = 0.02,
    minimum_rows: int = 50,
) -> dict[str, object]:
    failures: list[str] = []
    audit_reports: list[dict[str, object]] = []
    profile_tasks = profile["tasks"]
    for audit_index, metrics in enumerate(audits, start=1):
        task_metrics = metrics.get("tasks") or {}
        task_report: dict[str, object] = {}
        for task in OFFICIAL_TASKS:
            row = task_metrics.get(task) or {}
            count = int(row.get("count") or 0)
            accuracy = float(row.get("accuracy") or 0.0)
            target = float(profile_tasks[task]["accuracy"])
            gap = accuracy - target
            task_report[task] = {
                "count": count,
                "accuracy": accuracy,
                "official_accuracy": target,
                "gap": gap,
                "controller_action": controller_action(gap),
            }
            if count < minimum_rows:
                failures.append(f"audit_{audit_index}:{task}:insufficient_rows:{count}<{minimum_rows}")
            elif abs(gap) > tolerance:
                failures.append(f"audit_{audit_index}:{task}:accuracy_gap:{gap:+.6f}")
        if set(task_metrics) >= set(OFFICIAL_TASKS):
            reweighted = official_weighted_accuracy(profile, task_metrics)
            overall_gap = reweighted - float(profile["official_overall_accuracy"])
        else:
            reweighted = None
            overall_gap = None
        if overall_gap is None or abs(overall_gap) > tolerance:
            failures.append(
                f"audit_{audit_index}:reweighted_overall_gap:"
                f"{overall_gap if overall_gap is not None else 'missing_tasks'}"
            )
        audit_reports.append(
            {
                "audit_index": audit_index,
                "tasks": task_report,
                "official_weighted_accuracy": reweighted,
                "official_weighted_gap": overall_gap,
            }
        )
    if len(audits) != 2:
        failures.append(f"audit_batch_count:{len(audits)}!=2")
    return {
        "schema_version": "videoespresso_difficulty_acceptance_v1",
        "accepted": not failures,
        "tolerance": tolerance,
        "minimum_rows_per_task": minimum_rows,
        "audits": audit_reports,
        "failures": failures,
    }

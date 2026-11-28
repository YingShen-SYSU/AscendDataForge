from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_json, read_jsonl, sha256_file, write_json, write_jsonl


VALID_STATUSES = {"pass", "quarantine"}
VALID_SEVERITIES = {"none", "minor", "major", "critical"}
REVIEW_IDENTITY_FIELDS = (
    "id",
    "sample_id",
    "qa_id",
    "question",
    "answer",
    "source",
    "task",
    "reasoning_axis",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-all", type=Path, required=True)
    parser.add_argument("--audit-summary", type=Path, required=True)
    parser.add_argument("--review-queue", type=Path, nargs="+", required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def validate_decision(decision: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if decision.get("status") not in VALID_STATUSES:
        errors.append("invalid_status")
    if decision.get("severity") not in VALID_SEVERITIES:
        errors.append("invalid_severity")
    if decision.get("status") == "pass":
        for field in ("answerable", "answer_correct", "evidence_supported"):
            if not isinstance(decision.get(field), bool):
                errors.append(f"missing_boolean_{field}")
        if decision.get("severity") in {"major", "critical"}:
            errors.append("included_major_or_critical")
        if not decision.get("answerable") or not decision.get("answer_correct"):
            errors.append("included_invalid_answer")
        if not decision.get("evidence_supported"):
            errors.append("included_unsupported_evidence")
    if decision.get("status") == "quarantine" and not str(decision.get("notes") or "").strip():
        errors.append("quarantine_requires_notes")
    return errors


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = read_json(args.audit_summary)
    rows = list(read_jsonl(args.canonical_all))
    row_map = {row["id"]: row for row in rows}
    row_ids = set(row_map)
    queue = [row for path in args.review_queue for row in read_jsonl(path)]
    queue_ids = {row["id"] for row in queue}
    decisions = [row for path in args.decisions for row in read_jsonl(path)]
    decision_map = {row["id"]: row for row in decisions}

    errors: list[str] = []
    canonical_sha = sha256_file(args.canonical_all)
    audit_artifacts = audit.get("artifacts") or {}
    audit_counts = audit.get("counts") or {}
    if audit.get("schema_version") != "videoespresso_eval_audit_v1":
        errors.append("unexpected_audit_schema")
    if audit.get("hard_gate_pass") is not True:
        errors.append("hard_gate_not_passed")
    if (audit_artifacts.get("canonical_all") or {}).get("sha256") != canonical_sha:
        errors.append("canonical_sha_mismatch_with_audit")
    if audit_counts.get("qa_all") != len(rows):
        errors.append("canonical_count_mismatch_with_audit")
    if audit_counts.get("answer_eval_candidates") != sum(
        bool(row.get("answer_eval_candidate")) for row in rows
    ):
        errors.append("answer_candidate_count_mismatch_with_audit")
    if audit_counts.get("evidence_clean_candidates") != sum(
        bool(row.get("evidence_clean_candidate")) for row in rows
    ):
        errors.append("evidence_candidate_count_mismatch_with_audit")
    queue_hashes = {sha256_file(path) for path in args.review_queue}
    audit_review_sha = (audit_artifacts.get("review_queue") or {}).get("sha256")
    if not audit_review_sha or audit_review_sha not in queue_hashes:
        errors.append("audit_review_queue_not_bound")
    if len(row_ids) != len(rows):
        errors.append("duplicate_canonical_id")
    if len(queue_ids) != len(queue):
        errors.append("duplicate_review_queue_id")
    if len(decision_map) != len(decisions):
        errors.append("duplicate_decision_id")
    unknown_queue_ids = sorted(queue_ids - row_ids)
    if unknown_queue_ids:
        errors.append(f"review_ids_absent_from_canonical:{len(unknown_queue_ids)}")
    queue_identity_errors: dict[str, list[str]] = {}
    for review_row in queue:
        canonical_row = row_map.get(review_row["id"])
        if canonical_row is None:
            continue
        mismatches = [
            field
            for field in REVIEW_IDENTITY_FIELDS
            if review_row.get(field) != canonical_row.get(field)
        ]
        if mismatches:
            queue_identity_errors[review_row["id"]] = mismatches
    if queue_identity_errors:
        errors.append(f"review_identity_mismatch:{len(queue_identity_errors)}")
    missing = sorted(queue_ids - set(decision_map))
    extra = sorted(set(decision_map) - queue_ids)
    if missing:
        errors.append(f"missing_review_decisions:{len(missing)}")
    if extra:
        errors.append(f"unexpected_review_decisions:{len(extra)}")
    decision_errors: dict[str, list[str]] = {}
    for row_id, decision in decision_map.items():
        item_errors = validate_decision(decision)
        if item_errors:
            decision_errors[row_id] = item_errors
    if decision_errors:
        errors.append(f"invalid_review_decisions:{len(decision_errors)}")

    answer_eval: list[dict[str, Any]] = []
    evidence_clean: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    for row in rows:
        row_id = row["id"]
        decision = decision_map.get(row_id)
        include = bool(row.get("answer_eval_candidate"))
        reason = None
        if decision:
            include = include and decision.get("status") == "pass"
            reason = decision.get("notes") or decision.get("status")
        if include:
            frozen = {**row, "semantic_review": decision or {"status": "not_selected_for_review"}}
            answer_eval.append(frozen)
            if row.get("evidence_clean_candidate"):
                evidence_clean.append(frozen)
        else:
            quarantine.append(
                {
                    "id": row_id,
                    "sample_id": row.get("sample_id"),
                    "qa_id": row.get("qa_id"),
                    "quality_issues": (row.get("quality") or {}).get("issues") or [],
                    "integrity_errors": (row.get("integrity") or {}).get("errors") or [],
                    "decision": decision,
                    "reason": reason or "not_answer_eval_candidate",
                }
            )

    answer_path = args.output_dir / "answer_eval.jsonl"
    evidence_path = args.output_dir / "evidence_clean.jsonl"
    quarantine_path = args.output_dir / "quarantine.jsonl"
    write_jsonl(answer_path, sorted(answer_eval, key=lambda row: (row["sample_id"], row["qa_id"])))
    write_jsonl(evidence_path, sorted(evidence_clean, key=lambda row: (row["sample_id"], row["qa_id"])))
    write_jsonl(quarantine_path, sorted(quarantine, key=lambda row: (row["sample_id"], row["qa_id"])))

    quality_gate_pass = not errors and bool(answer_eval)
    summary = {
        "schema_version": "videoespresso_eval_freeze_v1",
        "quality_gate_pass": quality_gate_pass,
        "errors": errors,
        "decision_errors": decision_errors,
        "missing_decision_ids": missing,
        "unexpected_decision_ids": extra,
        "review_ids_absent_from_canonical": unknown_queue_ids,
        "review_identity_errors": queue_identity_errors,
        "counts": {
            "canonical_all": len(rows),
            "review_queue": len(queue),
            "review_decisions": len(decisions),
            "answer_eval": len(answer_eval),
            "answer_eval_videos": len({row["sample_id"] for row in answer_eval}),
            "evidence_clean": len(evidence_clean),
            "evidence_clean_videos": len({row["sample_id"] for row in evidence_clean}),
            "quarantine": len(quarantine),
        },
        "decision_status_counts": dict(sorted(Counter(row.get("status") for row in decisions).items())),
        "decision_severity_counts": dict(sorted(Counter(row.get("severity") for row in decisions).items())),
        "artifacts": {
            "audit_summary": {"path": str(args.audit_summary), "sha256": sha256_file(args.audit_summary)},
            "canonical_all": {"path": str(args.canonical_all), "sha256": canonical_sha},
            "answer_eval": {"path": str(answer_path), "sha256": sha256_file(answer_path)},
            "evidence_clean": {"path": str(evidence_path), "sha256": sha256_file(evidence_path)},
            "quarantine": {"path": str(quarantine_path), "sha256": sha256_file(quarantine_path)},
            "decisions": [
                {"path": str(path), "sha256": sha256_file(path)} for path in args.decisions
            ],
            "review_queues": [
                {"path": str(path), "sha256": sha256_file(path)} for path in args.review_queue
            ],
        },
    }
    write_json(args.output_dir / "freeze_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if quality_gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

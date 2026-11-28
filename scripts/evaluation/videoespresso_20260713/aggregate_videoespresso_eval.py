from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from videoespresso_eval_common import group_metric_rows, mean, read_json, read_jsonl, sha256_file, write_json


METRICS = ("exact_match", "token_f1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--merge-summary", type=Path, required=True)
    parser.add_argument("--freeze-summary", type=Path, required=True)
    parser.add_argument("--answer-manifest", type=Path, required=True)
    parser.add_argument("--scope-manifest", type=Path, required=True)
    parser.add_argument("--scope", choices=("answer_eval", "evidence_clean"), required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--expected-input-rows", type=int, required=True)
    parser.add_argument("--expected-scope-rows", type=int, required=True)
    return parser.parse_args()


def issue_stratum(row: dict[str, Any]) -> str:
    issues = row.get("quality_issues") or []
    return "clean" if not issues else "+".join(sorted(str(issue) for issue in issues))


def table(title: str, grouped: dict[str, dict[str, float | int]]) -> list[str]:
    lines = [f"## {title}", "", "| Group | Count | Exact | Token F1 |", "| --- | ---: | ---: | ---: |"]
    for label, metrics in grouped.items():
        lines.append(
            f"| {label.replace('|', '/')} | {int(metrics['count'])} | "
            f"{float(metrics['exact_match']):.4f} | {float(metrics['token_f1']):.4f} |"
        )
    lines.append("")
    return lines


def main() -> int:
    args = parse_args()
    rows = list(read_jsonl(args.predictions))
    answer_rows = list(read_jsonl(args.answer_manifest))
    scope_rows = list(read_jsonl(args.scope_manifest))
    merge = read_json(args.merge_summary)
    freeze = read_json(args.freeze_summary)
    ids = [str(row.get("id")) for row in rows]
    answer_ids = [str(row.get("id")) for row in answer_rows]
    scope_ids = [str(row.get("id")) for row in scope_rows]
    prediction_sha = sha256_file(args.predictions)
    answer_sha = sha256_file(args.answer_manifest)
    scope_sha = sha256_file(args.scope_manifest)
    errors: list[str] = []
    if len(rows) != args.expected_input_rows:
        errors.append(f"input_row_count:{len(rows)}!={args.expected_input_rows}")
    if len(answer_rows) != args.expected_input_rows:
        errors.append(f"answer_manifest_count:{len(answer_rows)}!={args.expected_input_rows}")
    if len(scope_rows) != args.expected_scope_rows:
        errors.append(f"scope_manifest_count:{len(scope_rows)}!={args.expected_scope_rows}")
    if len(set(ids)) != len(ids):
        errors.append("duplicate_prediction_id")
    if len(set(answer_ids)) != len(answer_ids):
        errors.append("duplicate_answer_manifest_id")
    if len(set(scope_ids)) != len(scope_ids):
        errors.append("duplicate_scope_manifest_id")
    if ids != answer_ids:
        errors.append(
            f"prediction_id_contract:missing={len(set(answer_ids) - set(ids))},"
            f"unexpected={len(set(ids) - set(answer_ids))},order_match={ids == answer_ids}"
        )
    if not set(scope_ids).issubset(set(answer_ids)):
        errors.append(f"scope_not_subset_of_answer:{len(set(scope_ids) - set(answer_ids))}")
    status_counts = Counter(str(row.get("status")) for row in rows)
    if status_counts != Counter({"ok": args.expected_input_rows}):
        errors.append(f"status_contract:{dict(sorted(status_counts.items()))}")

    expected_answer_sha = ((freeze.get("artifacts") or {}).get("answer_eval") or {}).get("sha256")
    expected_scope_sha = ((freeze.get("artifacts") or {}).get(args.scope) or {}).get("sha256")
    if freeze.get("quality_gate_pass") is not True:
        errors.append("quality_gate_not_passed")
    if expected_answer_sha != answer_sha:
        errors.append("answer_manifest_sha_mismatch")
    if expected_scope_sha != scope_sha:
        errors.append("scope_manifest_sha_mismatch")
    if merge.get("valid") is not True:
        errors.append("merge_summary_not_valid")
    if merge.get("output_sha256") != prediction_sha:
        errors.append("merge_output_sha_mismatch")
    if merge.get("manifest_sha256") != answer_sha:
        errors.append("merge_manifest_sha_mismatch")
    strict = merge.get("strict_contract") or {}
    expected_strict = {
        "rows": args.expected_input_rows,
        "unique_ids": args.expected_input_rows,
        "status_ok": args.expected_input_rows,
        "duplicates": 0,
        "missing": 0,
        "unexpected": 0,
        "errors": 0,
        "manifest_sha_unchanged": True,
    }
    if strict != expected_strict:
        errors.append(f"strict_merge_contract:{strict!r}")
    bad_prediction_manifest_sha = sum(row.get("manifest_sha256") != answer_sha for row in rows)
    if bad_prediction_manifest_sha:
        errors.append(f"prediction_manifest_sha_mismatch:{bad_prediction_manifest_sha}")
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    row_by_id = {str(row["id"]): row for row in rows}
    ok_rows = [row_by_id[row_id] for row_id in scope_ids]
    for row in ok_rows:
        row["issue_stratum"] = issue_stratum(row)

    overall = {
        "count": len(ok_rows),
        "exact_match": mean([float(row["exact_match"]) for row in ok_rows]),
        "token_f1": mean([float(row["token_f1"]) for row in ok_rows]),
        "mean_runtime_sec": mean([float(row["runtime_sec"]) for row in ok_rows]),
        "max_peak_memory_bytes": max((int(row.get("peak_memory_bytes") or 0) for row in ok_rows), default=0),
    }
    grouped = {
        name: group_metric_rows(ok_rows, name, METRICS)
        for name in ("source", "task", "reasoning_axis", "issue_stratum", "sample_id")
    }
    summary = {
        "schema_version": "videoespresso_qwen_metrics_v2",
        "scope": args.scope,
        "predictions": str(args.predictions.resolve()),
        "predictions_sha256": prediction_sha,
        "merge_summary": str(args.merge_summary.resolve()),
        "merge_summary_sha256": sha256_file(args.merge_summary),
        "freeze_summary": str(args.freeze_summary.resolve()),
        "freeze_summary_sha256": sha256_file(args.freeze_summary),
        "answer_manifest": str(args.answer_manifest.resolve()),
        "answer_manifest_sha256": answer_sha,
        "scope_manifest": str(args.scope_manifest.resolve()),
        "scope_manifest_sha256": scope_sha,
        "input_rows": len(rows),
        "scope_rows": len(ok_rows),
        "status_counts": dict(sorted(status_counts.items())),
        "strict_merge_contract": strict,
        "errors": [],
        "valid": True,
        "overall": overall,
        "grouped": grouped,
    }
    write_json(args.output_json, summary)
    lines = [
        "# VideoEspresso VideoVQA Evaluation Metrics",
        "",
        f"Valid: `{str(summary['valid']).lower()}`",
        "",
        "| Scope | Count | Exact | Token F1 | Mean runtime (s) | Peak GPU memory (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Overall | {overall['count']} | {overall['exact_match']:.4f} | {overall['token_f1']:.4f} | "
        f"{overall['mean_runtime_sec']:.3f} | {overall['max_peak_memory_bytes'] / 1024**3:.3f} |",
        "",
    ]
    for name in ("source", "task", "reasoning_axis", "issue_stratum"):
        lines.extend(table(name.replace("_", " ").title(), grouped[name]))
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

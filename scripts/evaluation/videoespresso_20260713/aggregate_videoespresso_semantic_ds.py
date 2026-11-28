from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from videoespresso_ds_semantic_common import read_json, read_jsonl, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--judge-summary", type=Path, required=True)
    parser.add_argument("--answer-manifest", type=Path, required=True)
    parser.add_argument("--scope-manifest", type=Path, required=True)
    parser.add_argument("--scope", choices=("answer_eval", "evidence_clean"), required=True)
    parser.add_argument("--expected-input-rows", type=int, default=468)
    parser.add_argument("--expected-scope-rows", type=int, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(bool(row["correct"]) for row in rows)
    reference_scores = [float(row["reference_score"]) for row in rows]
    max_distractor_scores = [float(row["max_distractor_score"]) for row in rows]
    margins = [float(row["reference_margin"]) for row in rows]
    failures = Counter(str(row.get("failure_reason") or "correct") for row in rows)
    return {
        "count": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else 0.0,
        "threshold_pass": sum(bool(row["threshold_pass"]) for row in rows),
        "threshold_pass_rate": sum(bool(row["threshold_pass"]) for row in rows) / len(rows) if rows else 0.0,
        "distractor_pass": sum(bool(row["distractor_pass"]) for row in rows),
        "distractor_pass_rate": sum(bool(row["distractor_pass"]) for row in rows) / len(rows) if rows else 0.0,
        "mean_reference_score": statistics.mean(reference_scores) if rows else 0.0,
        "median_reference_score": statistics.median(reference_scores) if rows else 0.0,
        "mean_max_distractor_score": statistics.mean(max_distractor_scores) if rows else 0.0,
        "mean_reference_margin": statistics.mean(margins) if rows else 0.0,
        "median_reference_margin": statistics.median(margins) if rows else 0.0,
        "borderline_reference_75_85": sum(75 <= score <= 85 for score in reference_scores),
        "failure_counts": dict(sorted(failures.items())),
    }


def grouped_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if field == "issue_stratum":
            issues = row.get("quality_issues") or []
            label = "clean" if not issues else "+".join(sorted(str(issue) for issue in issues))
        else:
            label = str(row.get(field) or "unknown")
        groups[label].append(row)
    return {label: metrics(group) for label, group in sorted(groups.items())}


def main() -> int:
    args = parse_args()
    if args.output_json.exists() or args.output_md.exists():
        raise FileExistsError("Refusing to overwrite semantic metric outputs")
    rows = read_jsonl(args.judgments)
    summary = read_json(args.judge_summary)
    answer_rows = read_jsonl(args.answer_manifest)
    scope_rows = read_jsonl(args.scope_manifest)
    judgment_sha = sha256_file(args.judgments)
    if summary.get("success") is not True or summary.get("output_sha256") != judgment_sha:
        raise RuntimeError("Judge summary/SHA contract failed")
    if len(rows) != args.expected_input_rows or summary.get("output_rows") != args.expected_input_rows:
        raise RuntimeError("Full judge row contract failed")
    ids = [str(row["id"]) for row in rows]
    answer_ids = [str(row["id"]) for row in answer_rows]
    scope_ids = [str(row["id"]) for row in scope_rows]
    if ids != answer_ids or len(ids) != len(set(ids)):
        raise RuntimeError("Full judge ID contract failed")
    if len(scope_ids) != args.expected_scope_rows or len(scope_ids) != len(set(scope_ids)):
        raise RuntimeError("Scope manifest ID contract failed")
    row_map = {str(row["id"]): row for row in rows}
    if set(scope_ids) - set(row_map):
        raise RuntimeError("Scope has IDs absent from judgments")
    selected = [row_map[row_id] for row_id in scope_ids]
    overall = metrics(selected)
    grouped = {
        field: grouped_metrics(selected, field)
        for field in ("cohort", "source", "task", "reasoning_axis", "issue_stratum")
    }
    output = {
        "schema_version": "videoespresso_ds_semantic_metrics_v1",
        "valid": True,
        "scope": args.scope,
        "judge_model": summary["judge_model"],
        "prediction_model": summary["prediction_model"],
        "threshold": summary["threshold"],
        "judgments": str(args.judgments.resolve()),
        "judgments_sha256": judgment_sha,
        "judge_summary": str(args.judge_summary.resolve()),
        "judge_summary_sha256": sha256_file(args.judge_summary),
        "answer_manifest_sha256": sha256_file(args.answer_manifest),
        "scope_manifest_sha256": sha256_file(args.scope_manifest),
        "input_rows": len(rows),
        "scope_rows": len(selected),
        "overall": overall,
        "grouped": grouped,
        "errors": [],
    }
    write_json(args.output_json, output)
    lines = [
        "# VideoEspresso DS-V4 Semantic Accuracy",
        "",
        f"- Scope: `{args.scope}`",
        f"- Prediction model: `{summary['prediction_model']}`",
        f"- Judge model: `{summary['judge_model']}`",
        f"- Threshold: `{summary['threshold']}`",
        f"- Valid: `true`",
        "",
        "| Count | Correct | Accuracy | Threshold pass | Distractor pass | Mean ref score | Mean max distractor | Mean margin |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {overall['count']} | {overall['correct']} | {overall['accuracy']:.4f} | "
        f"{overall['threshold_pass_rate']:.4f} | {overall['distractor_pass_rate']:.4f} | "
        f"{overall['mean_reference_score']:.2f} | {overall['mean_max_distractor_score']:.2f} | "
        f"{overall['mean_reference_margin']:.2f} |",
        "",
    ]
    for field in ("cohort", "source", "task", "reasoning_axis", "issue_stratum"):
        lines.extend(
            [
                f"## {field.replace('_', ' ').title()}",
                "",
                "| Group | Count | Correct | Accuracy | Mean ref score | Mean margin |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, values in grouped[field].items():
            lines.append(
                f"| {label.replace('|', '/')} | {values['count']} | {values['correct']} | "
                f"{values['accuracy']:.4f} | {values['mean_reference_score']:.2f} | "
                f"{values['mean_reference_margin']:.2f} |"
            )
        lines.append("")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

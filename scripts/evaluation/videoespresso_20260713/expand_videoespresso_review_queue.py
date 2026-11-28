from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_jsonl, sha256_file, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-all", type=Path, required=True)
    parser.add_argument("--original-queue", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def stratum(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("source") or ""), str(row.get("task") or ""), str(row.get("reasoning_axis") or ""))


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    canonical = list(read_jsonl(args.canonical_all))
    original_queue = list(read_jsonl(args.original_queue))
    queue_map = {row["id"]: row for row in original_queue}
    decisions = [row for path in args.decisions for row in read_jsonl(path)]
    decision_map = {row["id"]: row for row in decisions}
    errors: list[str] = []
    if len(decision_map) != len(decisions):
        errors.append("duplicate_decision_id")
    if set(decision_map) != set(queue_map):
        errors.append("decision_id_set_mismatch")

    triggers_by_stratum: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for row_id, decision in decision_map.items():
        queued = queue_map.get(row_id)
        if not queued:
            continue
        if (
            decision.get("status") == "quarantine"
            and decision.get("severity") in {"major", "critical"}
            and queued.get("review_reason") == "deterministic_stratified_clean_sample"
        ):
            triggers_by_stratum[stratum(queued)].append(row_id)

    original_ids = set(queue_map)
    expansion: list[dict[str, Any]] = []
    for row in canonical:
        key = stratum(row)
        if (
            key in triggers_by_stratum
            and row.get("answer_eval_candidate")
            and row["id"] not in original_ids
        ):
            expansion.append(
                {
                    **row,
                    "review_reason": "expanded_from_failed_clean_stratum",
                    "review_trigger_ids": sorted(triggers_by_stratum[key]),
                    "review_stratum": {
                        "source": key[0],
                        "task": key[1],
                        "reasoning_axis": key[2],
                    },
                }
            )
    expansion.sort(key=lambda row: (row["source"], row["task"], row["reasoning_axis"], row["sample_id"], row["qa_id"]))
    queue_path = args.output_dir / "semantic_review_expansion_queue.jsonl"
    template_path = args.output_dir / "semantic_review_expansion_decisions.template.jsonl"
    write_jsonl(queue_path, expansion)
    write_jsonl(
        template_path,
        [
            {
                "id": row["id"],
                "sample_id": row["sample_id"],
                "qa_id": row["qa_id"],
                "status": "pending",
                "severity": "pending",
                "answerable": None,
                "answer_correct": None,
                "evidence_supported": None,
                "notes": "",
                "review_reason": row["review_reason"],
                "review_stratum": row["review_stratum"],
                "review_trigger_ids": row["review_trigger_ids"],
            }
            for row in expansion
        ],
    )
    summary = {
        "schema_version": "videoespresso_semantic_review_expansion_v1",
        "valid": not errors,
        "errors": errors,
        "trigger_clean_failures": sum(len(values) for values in triggers_by_stratum.values()),
        "trigger_strata": [
            {
                "source": key[0],
                "task": key[1],
                "reasoning_axis": key[2],
                "trigger_ids": sorted(values),
            }
            for key, values in sorted(triggers_by_stratum.items())
        ],
        "expansion_rows": len(expansion),
        "expansion_videos": len({row["sample_id"] for row in expansion}),
        "artifacts": {
            "queue": {"path": str(queue_path), "sha256": sha256_file(queue_path)},
            "decision_template": {"path": str(template_path), "sha256": sha256_file(template_path)},
        },
    }
    write_json(args.output_dir / "expansion_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

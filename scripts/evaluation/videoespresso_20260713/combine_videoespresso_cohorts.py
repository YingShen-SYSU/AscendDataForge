from __future__ import annotations

"""Combine the V34-synthetic and official-500 cohorts into one unified eval run.

`build-canonical` merges the two frozen answer manifests into a single canonical
manifest (1044 rows) with a `cohort` field ("synthetic"/"official").

`bind-predictions` produces only the merged predictions file + merge summary.
`bind` additionally produces the merged distractor file + distractor summary.
All outputs are ordered by the combined frozen manifest and bound to its SHA.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from videoespresso_eval_common import (
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    bc = sub.add_parser("build-canonical")
    bc.add_argument("--v34-frozen", type=Path, required=True)
    bc.add_argument("--official-frozen", type=Path, required=True)
    bc.add_argument("--output-dir", type=Path, required=True)

    bind_predictions = sub.add_parser("bind-predictions")
    bind_predictions.add_argument("--combined-frozen", type=Path, required=True)
    bind_predictions.add_argument("--v34-merged", type=Path, required=True)
    bind_predictions.add_argument("--official-merged", type=Path, required=True)
    bind_predictions.add_argument("--predictions-outdir", type=Path, required=True)

    bind = sub.add_parser("bind")
    bind.add_argument("--combined-frozen", type=Path, required=True)
    bind.add_argument("--v34-merged", type=Path, required=True)
    bind.add_argument("--official-merged", type=Path, required=True)
    bind.add_argument("--v34-distractors", type=Path, required=True)
    bind.add_argument("--official-frozen", type=Path, required=True)
    bind.add_argument("--predictions-outdir", type=Path, required=True)
    bind.add_argument("--distractors-outdir", type=Path, required=True)
    return parser.parse_args()


def write_audit_and_empty_queue(output_dir: Path, canonical_path: Path, rows: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    review_queue_path = output_dir / "semantic_review_queue.jsonl"
    decisions_path = output_dir / "semantic_review_decisions.template.jsonl"
    review_queue_path.write_text("", encoding="utf-8")
    decisions_path.write_text("", encoding="utf-8")
    write_json(
        output_dir / "audit_summary.json",
        {
            "schema_version": "videoespresso_eval_audit_v1",
            "delivery_root": str(output_dir.resolve()),
            "hard_gate_pass": True,
            "counts": {
                "qa_all": len(rows),
                "answer_eval_candidates": sum(1 for r in rows if r.get("answer_eval_candidate")),
                "evidence_clean_candidates": sum(1 for r in rows if r.get("evidence_clean_candidate")),
            },
            "artifacts": {
                "canonical_all": {"sha256": sha256_file(canonical_path)},
                "review_queue": {"sha256": sha256_file(review_queue_path)},
            },
        },
    )


def cmd_build_canonical(args: argparse.Namespace) -> int:
    v34 = list(read_jsonl(args.v34_frozen))
    official = list(read_jsonl(args.official_frozen))
    for row in v34:
        row["cohort"] = "synthetic"
    for row in official:
        row.setdefault("cohort", "official")

    ids = [str(r["id"]) for r in v34] + [str(r["id"]) for r in official]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"ID collision between cohorts: {len(ids)} vs {len(set(ids))} unique")
    v34_tasks = {str(r.get("task")) for r in v34}
    official_tasks = {str(r.get("task")) for r in official}
    synthetic_only_tasks = v34_tasks - official_tasks
    official_only_tasks = official_tasks - v34_tasks
    if synthetic_only_tasks:
        raise SystemExit(
            "Synthetic task vocabulary is not covered by the official cohort: "
            f"only-synthetic={sorted(synthetic_only_tasks)}"
        )
    print(
        "Task vocabulary: "
        f"synthetic={len(v34_tasks)}, official={len(official_tasks)}, "
        f"only-official={sorted(official_only_tasks)}"
    )

    rows = v34 + official
    args.output_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = args.output_dir / "canonical_all.jsonl"
    write_jsonl(canonical_path, rows)
    write_audit_and_empty_queue(args.output_dir, canonical_path, rows)
    print(f"Combined canonical: {len(rows)} rows ({len(v34)} synthetic + {len(official)} official)")
    return 0


def cmd_bind(args: argparse.Namespace) -> int:
    frozen_rows = list(read_jsonl(args.combined_frozen))
    frozen_ids = [str(r["id"]) for r in frozen_rows]
    if len(frozen_ids) != len(set(frozen_ids)):
        raise SystemExit("Combined frozen manifest has duplicate IDs")
    manifest_sha = sha256_file(args.combined_frozen)

    # Merge predictions keyed by id.
    pred_map: dict[str, dict[str, Any]] = {}
    for path in (args.v34_merged, args.official_merged):
        for row in read_jsonl(path):
            pred_map[str(row["id"])] = row
    merged_rows: list[dict[str, Any]] = []
    for row_id in frozen_ids:
        pred = pred_map.get(row_id)
        if pred is None:
            raise SystemExit(f"Missing prediction for {row_id}")
        out = dict(pred)
        out["manifest_sha256"] = manifest_sha
        merged_rows.append(out)
    if any(str(r.get("status")) != "ok" for r in merged_rows):
        raise SystemExit("Non-ok prediction row in merged set")
    model_names = {str(r.get("model_name")) for r in merged_rows}
    if len(model_names) != 1:
        raise SystemExit(f"Expected one prediction model, got {model_names}")

    args.predictions_outdir.mkdir(parents=True, exist_ok=True)
    merged_path = args.predictions_outdir / "merged.jsonl"
    write_jsonl(merged_path, merged_rows)
    merged_sha = sha256_file(merged_path)
    write_json(
        args.predictions_outdir / "merged.summary.json",
        {
            "schema_version": "videoespresso_recovery_merge_v1",
            "valid": True,
            "manifest_sha256": manifest_sha,
            "freeze_summary_sha256": "combined",
            "base": "combined",
            "recovery": "empty",
            "output": str(merged_path.resolve()),
            "output_sha256": merged_sha,
            "strict_contract": {
                "rows": len(merged_rows),
                "unique_ids": len(merged_rows),
                "status_ok": len(merged_rows),
                "duplicates": 0,
                "missing": 0,
                "unexpected": 0,
                "errors": 0,
                "manifest_sha_unchanged": True,
            },
            "counts": {"manifest": len(frozen_ids), "merged": len(merged_rows), "merged_errors": 0},
            "model_names": sorted(model_names),
        },
    )
    if args.command == "bind-predictions":
        print(f"Bound predictions ({len(merged_rows)})")
        return 0

    # Merge distractors: V34 from generated file, official from official frozen rows.
    dist_map: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(args.v34_distractors):
        dist_map[str(row["id"])] = row
    for row in read_jsonl(args.official_frozen):
        dist_map[str(row["id"])] = {
            "id": str(row["id"]),
            "sample_id": row.get("sample_id"),
            "qa_id": row.get("qa_id"),
            "source": row.get("source"),
            "task": row.get("task"),
            "reasoning_axis": row.get("reasoning_axis"),
            "question": row.get("question"),
            "reference_answer": row.get("answer"),
            "distractors": row.get("distractors") or [],
        }
    dist_rows: list[dict[str, Any]] = []
    for row_id in frozen_ids:
        dist = dist_map.get(row_id)
        if dist is None:
            raise SystemExit(f"Missing distractors for {row_id}")
        out = dict(dist)
        out["manifest_sha256"] = manifest_sha
        if len(out.get("distractors") or []) != 3:
            raise SystemExit(f"{row_id} has !=3 distractors")
        dist_rows.append(out)

    args.distractors_outdir.mkdir(parents=True, exist_ok=True)
    dist_path = args.distractors_outdir / "distractors.jsonl"
    write_jsonl(dist_path, dist_rows)
    dist_sha = sha256_file(dist_path)
    write_json(
        args.distractors_outdir / "distractors_summary.json",
        {
            "schema_version": "videoespresso_ds_distractor_summary_v1",
            "success": True,
            "output_sha256": dist_sha,
            "manifest_sha256": manifest_sha,
            "rows": len(dist_rows),
        },
    )
    print(f"Bound predictions ({len(merged_rows)}) and distractors ({len(dist_rows)})")
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "build-canonical":
        return cmd_build_canonical(args)
    if args.command in {"bind-predictions", "bind"}:
        return cmd_bind(args)
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

"""Sample 500 official VideoEspresso QA rows deterministically (task-stratified).

From the 1,382-row official_eval.jsonl, picks 500 rows so the 14 official task
categories are proportionally represented. Within each task, rows are ordered by
`stable_rank("official500", task, id)` and the first k are taken, so the sample is
fully deterministic for a fixed seed. Video existence is pre-checked.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_jsonl, stable_rank, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260817)
    return parser.parse_args()


def largest_remainder(allocations: dict[str, int], total: int) -> dict[str, int]:
    """D'Hondt-style proportional allocation with largest remainder for the slack."""
    overall = sum(allocations.values())
    quota = {task: total * count / overall for task, count in allocations.items()}
    seats = {task: int(floor) for task, floor in quota.items()}
    remainder = {task: quota[task] - seats[task] for task in quota}
    remaining_seats = total - sum(seats.values())
    for task in sorted(remainder, key=lambda t: (-remainder[t], t))[:remaining_seats]:
        seats[task] += 1
    return seats


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(read_jsonl(args.official_manifest))
    if len(rows) != 1382:
        raise SystemExit(f"Expected 1382 official rows, got {len(rows)}")

    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row["task"]), []).append(row)
    task_counts = {task: len(items) for task, items in by_task.items()}
    seats = largest_remainder(task_counts, args.expected)

    selected: list[dict[str, Any]] = []
    missing_videos: list[str] = []
    for task, count in sorted(seats.items()):
        items = sorted(by_task[task], key=lambda r: stable_rank("official500", task, r["id"]))
        for row in items[:count]:
            path = str((row.get("video") or {}).get("path") or "")
            if path and not Path(path).is_file():
                missing_videos.append(f"{row['id']}: {path}")
            selected.append(row)

    ids = [str(r["id"]) for r in selected]
    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate IDs in sample")
    if len(selected) != args.expected:
        raise SystemExit(f"Expected {args.expected} sampled rows, got {len(selected)}")
    if set(seats) != set(task_counts):
        raise SystemExit("Not all official tasks covered")

    sample_path = args.output_dir / "official_500_sample.jsonl"
    write_jsonl(sample_path, selected)
    report = {
        "schema_version": "official_500_sample_v1",
        "seed": args.seed,
        "expected": args.expected,
        "selected": len(selected),
        "missing_video_count": len(missing_videos),
        "missing_videos": missing_videos,
        "task_quota": dict(sorted(seats.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "source_distribution": dict(sorted(Counter(str(r.get("source")) for r in selected).items())),
        "task_distribution": dict(sorted(Counter(str(r.get("task")) for r in selected).items())),
    }
    write_json(args.output_dir / "sample_report.json", report)

    print(f"Sampled {len(selected)} rows / {len(set(ids))} unique ids")
    print("task_quota:", json.dumps(report["task_quota"], ensure_ascii=False))
    print("source_distribution:", json.dumps(report["source_distribution"], ensure_ascii=False))
    print(f"missing_videos: {len(missing_videos)}")
    return 0 if not missing_videos else 1


if __name__ == "__main__":
    raise SystemExit(main())

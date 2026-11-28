from __future__ import annotations

"""Build the VideoEspresso eval manifest (canonical + audit) for a 500-row official sample.

Maps official MCQ rows into the open-ended evaluator contract: `answer` becomes the
long-form `reference_answer`, `task` is normalized to the canonical family used by
the V34 synthetic cohort, `reasoning_axis` stays None (official has no axis), and
the official `distractors` (3) are preserved for reuse by the semantic judge.
"""

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_jsonl, sha256_file, write_json, write_jsonl


# Official task name -> canonical family (must match the V34 synthetic vocabulary).
TASK_NORMALIZATION = {
    "Narrative Analysis": "Narrative Analysis",
    "Event Dynamic Analysis": "Event Dynamic",
    "Preparation Steps / Ingredient Analysis": "Preparation Steps",
    "Causal Analysis": "Causal Analysis",
    "Theme Analysis": "Theme Analysis",
    "Contextual Analysis": "Contextual Analysis",
    "Influence Analysis": "Influence Analysis",
    "Role Analysis": "Role Analysis",
    "Interaction Analysis": "Interaction Analysis",
    "Behavior Analysis": "Behavior Analysis",
    "Emotion Analysis": "Emotion Analysis",
    "Cooking Process": "Cooking Process",
    "Traffic Analysis": "Traffic Analysis",
    "Situation Analysis": "Situation Analysis",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=500)
    return parser.parse_args()


def extract_distractors(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return up to 3 official distractors as {text: ...} (from distractors/options)."""
    distractors = []
    for item in row.get("distractors") or []:
        text = str(item.get("text") or "").strip()
        if text:
            distractors.append({"text": text})
    if len(distractors) < 3:
        # Fall back to options that are not the correct label.
        correct = row.get("correct_label")
        for opt in row.get("options") or []:
            if opt.get("label") != correct and len(distractors) < 3:
                text = str(opt.get("text") or "").strip()
                if text:
                    distractors.append({"text": text})
    return distractors


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample = list(read_jsonl(args.sample))
    if len(sample) != args.expected:
        raise SystemExit(f"Expected {args.expected} sample rows, got {len(sample)}")

    rows: list[dict[str, Any]] = []
    task_norm_hits: Counter[str] = Counter()
    for row in sample:
        task_raw = str(row.get("task") or "")
        task = TASK_NORMALIZATION.get(task_raw)
        if task is None:
            raise SystemExit(f"Unmapped official task: {task_raw!r}")
        task_norm_hits[task] += 1
        reference = str(row.get("reference_answer") or "").strip() or str(row.get("answer") or "").strip()
        rows.append(
            {
                "id": str(row["id"]),
                "sample_id": str(row.get("sample_id") or ""),
                "qa_id": str(row.get("qa_id") or ""),
                "source": str(row.get("source") or "unknown"),
                "video": {
                    "path": (row.get("video") or {}).get("path"),
                    "media_audit": (row.get("video") or {}).get("media_audit") or {},
                },
                "question": row.get("question"),
                "answer": reference,
                "task": task,
                "task_raw": task_raw,
                "reasoning_axis": None,
                "reasoning_scope": None,
                "evidence_frames": [],
                "multimodal_cot": {},
                "quality": row.get("quality") or {"issues": []},
                "integrity": {"errors": [], "warnings": []},
                "answer_eval_candidate": True,
                "evidence_clean_candidate": True,
                "cohort": "official",
                "options": row.get("options") or [],
                "correct_label": row.get("correct_label"),
                "distractors": extract_distractors(row),
            }
        )

    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate IDs in official manifest build")
    for row in rows:
        audit = row["video"]["media_audit"]
        has_frames = audit.get("nb_frames") is not None
        has_dur_fps = audit.get("duration_sec") is not None and audit.get("avg_frame_rate") is not None
        if not (has_frames or has_dur_fps):
            raise SystemExit(f"Row {row['id']} lacks usable media_audit")
        if not str(row["video"].get("path") or ""):
            raise SystemExit(f"Row {row['id']} lacks video.path")
        if len(row.get("distractors") or []) != 3:
            raise SystemExit(f"Row {row['id']} has !=3 distractors: {len(row.get('distractors') or [])}")

    canonical_path = args.output_dir / "canonical_all.jsonl"
    write_jsonl(canonical_path, rows)
    review_queue_path = args.output_dir / "semantic_review_queue.jsonl"
    decisions_path = args.output_dir / "semantic_review_decisions.template.jsonl"
    review_queue_path.write_text("", encoding="utf-8")
    decisions_path.write_text("", encoding="utf-8")
    hard_gate_pass = True
    write_json(
        args.output_dir / "audit_summary.json",
        {
            "schema_version": "videoespresso_eval_audit_v1",
            "delivery_root": str(args.sample.resolve()),
            "hard_gate_pass": hard_gate_pass,
            "counts": {
                "qa_all": len(rows),
                "answer_eval_candidates": sum(1 for r in rows if r["answer_eval_candidate"]),
                "evidence_clean_candidates": sum(1 for r in rows if r["evidence_clean_candidate"]),
            },
            "artifacts": {
                "canonical_all": {"sha256": sha256_file(canonical_path)},
                "review_queue": {"sha256": sha256_file(review_queue_path)},
            },
        },
    )

    print(f"Built official manifest: {len(rows)} rows")
    print("task_distribution:", dict(sorted(task_norm_hits.items())))
    print("source_distribution:", dict(sorted(Counter(str(r['source']) for r in rows).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

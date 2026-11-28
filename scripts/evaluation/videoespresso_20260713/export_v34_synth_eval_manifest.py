from __future__ import annotations

"""Export V34 synthesis output into the VideoEspresso open-ended eval manifest format.

The V34 pipeline writes per-video step1/step4 artifacts under
`<v34_root>/videos/<sample_id>/`. This script aggregates those QA items into a
single canonical JSONL with global-unique IDs, attaches `video.media_audit`
(matched from the frozen official manifest, with ffprobe fallback), and emits the
`audit_summary.json` consumed by `freeze_videoespresso_eval_manifest.py`.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from build_videoespresso_eval_manifest import inspect_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v34-root", type=Path, required=True)
    parser.add_argument("--official-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--media-check", choices=("none", "probe", "full"), default="probe")
    parser.add_argument("--media-workers", type=int, default=4)
    parser.add_argument("--media-timeout", type=int, default=1800)
    parser.add_argument("--expected-qa", type=int, default=544)
    parser.add_argument("--expected-samples", type=int, default=337)
    return parser.parse_args()


def build_official_media_map(official_manifest: Path) -> dict[str, dict[str, Any]]:
    """Map normalized video paths -> {source, video, media_audit} from the official manifest."""
    media_map: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(official_manifest):
        video = row.get("video") or {}
        audit = video.get("media_audit") or {}
        source = str(row.get("source") or "unknown")
        keys = []
        for key in ("path", "relative_path"):
            if video.get(key):
                keys.append(str(video[key]))
        if audit.get("path"):
            keys.append(str(audit["path"]))
        entry = {"source": source, "video": video, "media_audit": audit}
        for key in keys:
            norm = str(key).lstrip("/")
            media_map.setdefault(norm, entry)
    return media_map


def probe_video(path: str, mode: str, timeout: int) -> dict[str, Any]:
    return inspect_video(path, mode, timeout)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    media_map = build_official_media_map(args.official_manifest)

    sample_dirs = sorted(args.v34_root.glob("videos/*"))
    rows: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    missing_media: list[str] = []

    # First pass: collect step4 QA rows and the video path per sample.
    pending_probe: list[tuple[str, str]] = []  # (sample_id, video_path) needing ffprobe
    per_sample: dict[str, dict[str, Any]] = {}
    for sample_dir in sample_dirs:
        step4_path = sample_dir / "step4_quality_cleaned.json"
        step1_path = sample_dir / "step1_caption_groups.json"
        if not step4_path.is_file() or not step1_path.is_file():
            continue
        sample_id = sample_dir.name
        step4 = read_json(step4_path)
        step1 = read_json(step1_path)
        video_path = str((step1.get("video") or {}).get("path") or "")
        per_sample[sample_id] = {"step4": step4, "video_path": video_path}
        sample_ids.add(sample_id)
        if not media_map.get(video_path.lstrip("/")):
            pending_probe.append((sample_id, video_path))

    # Probe fallback for unmatched videos.
    probe_audits: dict[str, dict[str, Any]] = {}
    if args.media_check != "none" and pending_probe:
        with ThreadPoolExecutor(max_workers=args.media_workers) as pool:
            futures = {
                pool.submit(probe_video, path, args.media_check, args.media_timeout): sample_id
                for sample_id, path in pending_probe
            }
            for future in as_completed(futures):
                sample_id = futures[future]
                try:
                    audit = future.result()
                except Exception as exc:  # noqa: BLE001
                    audit = {"path": pending_probe[[s for s, _ in pending_probe].index(sample_id)][1], "errors": [f"probe_exception:{type(exc).__name__}"], "exists": False}
                probe_audits[sample_id] = audit

    # Second pass: build canonical rows.
    for sample_id, info in sorted(per_sample.items()):
        step4 = info["step4"]
        video_path = info["video_path"]
        norm = video_path.lstrip("/")
        match = media_map.get(norm)
        media_audit: dict[str, Any] | None = None
        source = "unknown"
        if match:
            media_audit = match["media_audit"]
            source = match["source"]
        elif sample_id in probe_audits:
            audit = probe_audits[sample_id]
            media_audit = audit if audit.get("probe_ok") else None
            if audit.get("probe_ok"):
                source = "unknown"
        if media_audit is None:
            missing_media.append(sample_id)

        for qa in step4.get("qa_items") or []:
            qa_id = str(qa.get("id") or "")
            global_id = f"{sample_id}:{qa_id}"
            errors: list[str] = []
            if media_audit is None:
                errors.append("missing_media_audit")
            if not (qa.get("question") or "").strip():
                errors.append("missing_question")
            if not (qa.get("answer") or "").strip():
                errors.append("missing_answer")
            if not str(qa.get("task") or "").strip():
                errors.append("missing_task")
            if not str(qa.get("reasoning_axis") or "").strip():
                errors.append("missing_reasoning_axis")
            rows.append(
                {
                    "id": global_id,
                    "sample_id": sample_id,
                    "qa_id": qa_id,
                    "source": source,
                    "video": {
                        "path": video_path,
                        "media_audit": media_audit or {},
                    },
                    "question": qa.get("question"),
                    "answer": qa.get("answer"),
                    "task": qa.get("task"),
                    "reasoning_axis": qa.get("reasoning_axis"),
                    "reasoning_scope": qa.get("reasoning_scope"),
                    "source_caption_group_id": qa.get("source_caption_group_id"),
                    "evidence_frames": qa.get("evidence_frames") or [],
                    "multimodal_cot": qa.get("multimodal_cot") or {},
                    "quality": {"issues": [], "qa_score": None, "multimodal_score": None, "coverage": {}},
                    "integrity": {"errors": errors, "warnings": []},
                    "answer_eval_candidate": not errors,
                    "evidence_clean_candidate": not errors,
                }
            )

    ids = [str(r["id"]) for r in rows]
    sample_ids_unique = {str(r["sample_id"]) for r in rows}
    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate global IDs in export")
    if len(rows) != args.expected_qa:
        raise SystemExit(f"Expected {args.expected_qa} QA rows, got {len(rows)}")
    if len(sample_ids_unique) != args.expected_samples:
        raise SystemExit(f"Expected {args.expected_samples} samples, got {len(sample_ids_unique)}")
    for row in rows:
        audit = row["video"]["media_audit"]
        has_frames = audit.get("nb_frames") is not None
        has_dur_fps = audit.get("duration_sec") is not None and audit.get("avg_frame_rate") is not None
        if not (has_frames or has_dur_fps):
            raise SystemExit(f"Row {row['id']} lacks usable media_audit for frame planning")
        if not row["answer_eval_candidate"]:
            raise SystemExit(f"Row {row['id']} fails candidate gate: {row['integrity']['errors']}")

    canonical_path = args.output_dir / "canonical_all.jsonl"
    write_jsonl(canonical_path, rows)
    media_audit_report: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row["sample_id"])
        if sid not in media_audit_report:
            media_audit_report[sid] = {
                "video_path": row["video"]["path"],
                "media_audit": row["video"]["media_audit"],
            }
    write_json(args.output_dir / "media_audit.json", media_audit_report)
    hard_gate_pass = len(missing_media) == 0 and all(r["answer_eval_candidate"] for r in rows)
    # Empty review queue + template decisions (no semantic review for synthetic data).
    review_queue_path = args.output_dir / "semantic_review_queue.jsonl"
    decisions_path = args.output_dir / "semantic_review_decisions.template.jsonl"
    review_queue_path.write_text("", encoding="utf-8")
    decisions_path.write_text("", encoding="utf-8")
    # Rewrite audit_summary with the real review-queue SHA.
    audit_artifacts = {
        "canonical_all": {"sha256": sha256_file(canonical_path)},
        "review_queue": {"sha256": sha256_file(review_queue_path)},
    }
    audit_summary = {
        "schema_version": "videoespresso_eval_audit_v1",
        "delivery_root": str(args.v34_root.resolve()),
        "hard_gate_pass": hard_gate_pass,
        "counts": {
            "qa_all": len(rows),
            "answer_eval_candidates": sum(1 for r in rows if r["answer_eval_candidate"]),
            "evidence_clean_candidates": sum(1 for r in rows if r["evidence_clean_candidate"]),
        },
        "artifacts": audit_artifacts,
    }
    write_json(args.output_dir / "audit_summary.json", audit_summary)

    print(f"Exported {len(rows)} QA rows / {len(sample_ids_unique)} samples")
    print("task_distribution:", dict(Counter(str(r['task']) for r in rows)))
    print("axis_distribution:", dict(Counter(str(r['reasoning_axis']) for r in rows)))
    print("source_distribution:", dict(Counter(str(r['source']) for r in rows)))
    print(f"hard_gate_pass: {hard_gate_pass}")
    print(f"missing_media_samples: {len(missing_media)}")
    return 0 if hard_gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

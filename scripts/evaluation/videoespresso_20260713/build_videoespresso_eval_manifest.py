from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

from videoespresso_eval_common import (
    is_finite_number,
    read_json,
    sha256_file,
    stable_rank,
    write_json,
    write_jsonl,
)


ANSWER_BLOCKING_ISSUES = {
    "caption_copy_answer",
    "missing_or_unknown_reasoning_axis",
    "shallow_question",
    "unknown_task",
}

EVIDENCE_BLOCKING_ISSUES = {
    "evidence_frame_coverage_gap",
    "incomplete_selected_caption_coverage",
    "incomplete_temporal_coverage",
    "missing_spatial_grounding",
    "single_frame_reasoning",
    "weak_clip_alignment",
    "weak_temporal_match",
}

REVIEW_TRIGGER_ISSUES = ANSWER_BLOCKING_ISSUES | EVIDENCE_BLOCKING_ISSUES | {
    "abstract_key_item",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, default=99)
    parser.add_argument("--expected-qa", type=int, default=538)
    parser.add_argument("--expected-shallow", type=int, default=5)
    parser.add_argument("--review-clean-total", type=int, default=54)
    parser.add_argument("--media-check", choices=("none", "probe", "full"), default="probe")
    parser.add_argument("--media-workers", type=int, default=4)
    parser.add_argument("--media-timeout", type=int, default=1800)
    parser.add_argument("--bbox-tolerance", type=float, default=1.0)
    parser.add_argument("--bbox-relative-tolerance", type=float, default=0.025)
    parser.add_argument("--timestamp-tolerance", type=float, default=1.0)
    return parser.parse_args()


def select_manifest_path(delivery_root: Path) -> Path:
    candidates = (
        delivery_root / "selected_step2_completed_99_manifest.json",
        delivery_root / "selected_99_manifest.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No completed-sample manifest found under {delivery_root}")


def quality_maps(report: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    qa_rows = report.get("qa_quality") or []
    mm_rows = report.get("multimodal_cot_quality") or []
    qa_map = {str(row.get("qa_id")): row for row in qa_rows if isinstance(row, dict)}
    mm_map = {str(row.get("qa_id")): row for row in mm_rows if isinstance(row, dict)}
    return qa_map, mm_map


def merge_quality(qa_row: dict[str, Any] | None, mm_row: dict[str, Any] | None) -> dict[str, Any]:
    qa_row = qa_row or {}
    mm_row = mm_row or {}
    issues = sorted(
        {
            str(issue)
            for issue in list(qa_row.get("issues") or []) + list(mm_row.get("issues") or [])
            if str(issue).strip()
        }
    )
    return {
        "issues": issues,
        "qa_score": qa_row.get("score"),
        "multimodal_score": mm_row.get("score"),
        "coverage": mm_row.get("coverage") or {},
    }


def run_process(command: list[str], timeout: int) -> tuple[int, str, str]:
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def inspect_video(path: str, mode: str, timeout: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": path,
        "exists": Path(path).is_file(),
        "probe_ok": False,
        "decode_ok": None,
        "errors": [],
    }
    if not result["exists"]:
        result["errors"].append("missing_video")
        return result
    if mode == "none":
        result["probe_ok"] = True
        return result
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        result["errors"].append("ffprobe_not_found")
        return result
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration:format=duration,size",
        "-of",
        "json",
        path,
    ]
    try:
        code, stdout, stderr = run_process(command, min(timeout, 180))
    except subprocess.TimeoutExpired:
        result["errors"].append("ffprobe_timeout")
        return result
    if code != 0:
        result["errors"].append("ffprobe_failed")
        result["probe_stderr"] = stderr[-2000:]
        return result
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        result["errors"].append("ffprobe_invalid_json")
        return result
    streams = payload.get("streams") or []
    if not streams:
        result["errors"].append("missing_video_stream")
        return result
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    raw_duration = stream.get("duration") or (payload.get("format") or {}).get("duration") or 0
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError):
        duration = 0.0
    result.update(
        {
            "probe_ok": width > 0 and height > 0 and duration > 0,
            "width": width,
            "height": height,
            "duration_sec": duration,
            "codec_name": stream.get("codec_name"),
            "avg_frame_rate": stream.get("avg_frame_rate"),
            "nb_frames": stream.get("nb_frames"),
            "size_bytes": int((payload.get("format") or {}).get("size") or 0),
        }
    )
    if not result["probe_ok"]:
        result["errors"].append("invalid_video_metadata")
    if mode != "full" or not result["probe_ok"]:
        return result
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        result["errors"].append("ffmpeg_not_found")
        result["decode_ok"] = False
        return result
    decode_command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-f",
        "null",
        "-",
    ]
    try:
        code, _stdout, stderr = run_process(decode_command, timeout)
    except subprocess.TimeoutExpired:
        result["decode_ok"] = False
        result["errors"].append("full_decode_timeout")
        return result
    result["decode_ok"] = code == 0
    if code != 0:
        result["errors"].append("full_decode_failed")
        result["decode_stderr"] = stderr[-4000:]
    return result


def inspect_image(path: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if path in cache:
        return cache[path]
    result: dict[str, Any] = {"path": path, "exists": Path(path).is_file(), "ok": False}
    if not result["exists"]:
        result["error"] = "missing_evidence_frame"
        cache[path] = result
        return result
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            result["width"], result["height"] = image.size
        result["ok"] = bool(result["width"] > 0 and result["height"] > 0)
    except Exception as exc:  # noqa: BLE001 - the audit must preserve decode failures
        result["error"] = f"evidence_frame_decode_failed:{type(exc).__name__}:{exc}"
    cache[path] = result
    return result


def validate_bbox(
    bbox: Any,
    width: int,
    height: int,
    tolerance: float,
) -> tuple[list[str], bool]:
    errors: list[str] = []
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(is_finite_number(v) for v in bbox):
        return ["invalid_bbox_schema"], False
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if x2 <= x1 or y2 <= y1:
        errors.append("non_positive_bbox_area")
    if x1 < -tolerance or y1 < -tolerance or x2 > width + tolerance or y2 > height + tolerance:
        errors.append("bbox_out_of_bounds")
    clipped = x1 < 0 or y1 < 0 or x2 > width or y2 > height
    return errors, clipped


def selected_benchmark_fields(record: dict[str, Any]) -> dict[str, Any]:
    names = (
        "bench_index",
        "official_task",
        "official_canonical_task",
        "official_question",
        "official_answer",
        "official_correct_answer",
        "official_options",
        "official_key_item",
        "official_evidence",
    )
    return {name: record.get(name) for name in names if name in record}


def build_review_queue(rows: list[dict[str, Any]], clean_total: int) -> list[dict[str, Any]]:
    flagged = [
        row
        for row in rows
        if row["integrity"]["errors"]
        or REVIEW_TRIGGER_ISSUES.intersection(row["quality"]["issues"])
    ]
    flagged_ids = {row["id"] for row in flagged}
    clean_pool = [
        row
        for row in rows
        if row["answer_eval_candidate"] and not row["quality"]["issues"] and row["id"] not in flagged_ids
    ]
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in clean_pool:
        key = (str(row.get("source")), str(row.get("task")), str(row.get("reasoning_axis")))
        strata[key].append(row)
    representatives: list[dict[str, Any]] = []
    for key, members in strata.items():
        representatives.append(min(members, key=lambda row: stable_rank("clean-review", key, row["id"])))
    representatives.sort(key=lambda row: stable_rank("stratum-order", row["source"], row["task"], row["reasoning_axis"]))
    selected = representatives[:clean_total]
    selected_ids = {row["id"] for row in selected}
    if len(selected) < clean_total:
        remainder = sorted(
            (row for row in clean_pool if row["id"] not in selected_ids),
            key=lambda row: stable_rank("clean-fill", row["id"]),
        )
        selected.extend(remainder[: clean_total - len(selected)])
    queue: list[dict[str, Any]] = []
    for row in flagged + selected:
        reason = "quality_or_integrity_flag" if row["id"] in flagged_ids else "deterministic_stratified_clean_sample"
        queue.append({**row, "review_reason": reason})
    deduplicated = {row["id"]: row for row in queue}
    return sorted(deduplicated.values(), key=lambda row: (row["sample_id"], row["qa_id"]))


def issue_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(row["quality"]["issues"])
    return dict(sorted(counts.items()))


def main() -> int:
    args = parse_args()
    delivery_root = args.delivery_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    global_errors: list[str] = []
    manifest_path = select_manifest_path(delivery_root)
    manifest = read_json(manifest_path)
    if not isinstance(manifest, list):
        raise TypeError(f"{manifest_path} must contain a JSON array")
    manifest_map = {str(record.get("sample_id")): record for record in manifest if isinstance(record, dict)}
    if len(manifest_map) != args.expected_samples:
        global_errors.append(f"manifest_sample_count:{len(manifest_map)}!={args.expected_samples}")

    step3_paths = sorted(delivery_root.glob("ve500_*/*_step3_multimodal_cot_compact.json"))
    quality_paths = sorted(delivery_root.glob("ve500_*/*_step3_quality_report.json"))
    step3_by_sample: dict[str, Path] = {}
    quality_by_sample: dict[str, Path] = {}
    for path in step3_paths:
        sample_id = path.name.split("_step3_", 1)[0]
        step3_by_sample[sample_id] = path
    for path in quality_paths:
        sample_id = path.name.split("_step3_", 1)[0]
        quality_by_sample[sample_id] = path

    sample_sets = {
        "manifest": set(manifest_map),
        "step3": set(step3_by_sample),
        "quality": set(quality_by_sample),
    }
    if not (sample_sets["manifest"] == sample_sets["step3"] == sample_sets["quality"]):
        global_errors.append("sample_id_set_mismatch")

    video_paths: dict[str, str] = {}
    loaded_samples: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for sample_id in sorted(sample_sets["manifest"] | sample_sets["step3"] | sample_sets["quality"]):
        if sample_id not in manifest_map or sample_id not in step3_by_sample or sample_id not in quality_by_sample:
            continue
        step3 = read_json(step3_by_sample[sample_id])
        quality = read_json(quality_by_sample[sample_id])
        loaded_samples[sample_id] = (step3, quality)
        video_path = str((step3.get("video") or {}).get("path") or manifest_map[sample_id].get("local_video_path") or "")
        video_paths[sample_id] = video_path

    media_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.media_workers)) as executor:
        futures = {
            executor.submit(inspect_video, path, args.media_check, args.media_timeout): sample_id
            for sample_id, path in video_paths.items()
        }
        for future in as_completed(futures):
            sample_id = futures[future]
            try:
                media_results[sample_id] = future.result()
            except Exception as exc:  # noqa: BLE001
                media_results[sample_id] = {
                    "path": video_paths[sample_id],
                    "exists": Path(video_paths[sample_id]).is_file(),
                    "probe_ok": False,
                    "decode_ok": False,
                    "errors": [f"media_audit_exception:{type(exc).__name__}:{exc}"],
                }

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    image_cache: dict[str, dict[str, Any]] = {}
    clipped_bbox_count = 0

    for sample_id in sorted(loaded_samples):
        step3, quality_report = loaded_samples[sample_id]
        manifest_row = manifest_map[sample_id]
        qa_quality_map, mm_quality_map = quality_maps(quality_report)
        qa_items = step3.get("qa_items") or []
        if not isinstance(qa_items, list):
            global_errors.append(f"{sample_id}:qa_items_not_list")
            continue
        if len(qa_quality_map) != len(qa_items) or len(mm_quality_map) != len(qa_items):
            global_errors.append(
                f"{sample_id}:quality_row_count_mismatch:{len(qa_items)}:{len(qa_quality_map)}:{len(mm_quality_map)}"
            )
        per_sample_ids: set[str] = set()
        for qa in qa_items:
            qa_id = str(qa.get("id") or "")
            global_id = f"{sample_id}:{qa_id}"
            errors: list[str] = []
            warnings: list[str] = []
            if not qa_id:
                errors.append("missing_qa_id")
            if qa_id in per_sample_ids:
                errors.append("duplicate_qa_id_within_sample")
            per_sample_ids.add(qa_id)
            if global_id in seen_ids:
                errors.append("duplicate_global_id")
            seen_ids.add(global_id)
            for field_name in ("question", "answer", "task", "reasoning_axis"):
                if not str(qa.get(field_name) or "").strip():
                    errors.append(f"missing_{field_name}")

            quality = merge_quality(qa_quality_map.get(qa_id), mm_quality_map.get(qa_id))
            if qa_id not in qa_quality_map:
                errors.append("missing_qa_quality")
            if qa_id not in mm_quality_map:
                errors.append("missing_multimodal_quality")

            evidence_frames = qa.get("evidence_frames") or []
            if not isinstance(evidence_frames, list) or not evidence_frames:
                errors.append("missing_evidence_frames")
                evidence_frames = []
            source_core_ids = {str(value) for value in (qa.get("source_core_frame_ids") or [])}
            evidence_core_ids = {str(frame.get("core_frame_id")) for frame in evidence_frames if isinstance(frame, dict)}
            if source_core_ids != evidence_core_ids:
                errors.append("source_core_frame_id_mismatch")

            media = media_results.get(sample_id) or {}
            if media.get("errors"):
                errors.extend(f"video:{value}" for value in media["errors"])
            duration = float(media.get("duration_sec") or manifest_row.get("duration_sec") or 0.0)
            for frame in evidence_frames:
                if not isinstance(frame, dict):
                    errors.append("invalid_evidence_frame_schema")
                    continue
                frame_path = str(frame.get("frame_path") or "")
                image_info = inspect_image(frame_path, image_cache)
                if not image_info.get("ok"):
                    errors.append(str(image_info.get("error") or "invalid_evidence_frame"))
                timestamp = frame.get("timestamp_sec")
                if not is_finite_number(timestamp):
                    errors.append("invalid_evidence_timestamp")
                elif duration > 0 and (float(timestamp) < -args.timestamp_tolerance or float(timestamp) > duration + args.timestamp_tolerance):
                    errors.append("evidence_timestamp_out_of_range")

            multimodal_cot = qa.get("multimodal_cot") or {}
            spatial = multimodal_cot.get("spatial_annotations") or []
            temporal = multimodal_cot.get("temporal_annotations") or []
            for annotation in spatial:
                if not isinstance(annotation, dict):
                    errors.append("invalid_spatial_annotation_schema")
                    continue
                core_id = str(annotation.get("core_frame_id") or "")
                if core_id not in source_core_ids:
                    errors.append("spatial_core_frame_id_mismatch")
                frame_path = str(annotation.get("frame_path") or "")
                image_info = inspect_image(frame_path, image_cache)
                if not image_info.get("ok"):
                    errors.append(str(image_info.get("error") or "invalid_spatial_frame"))
                    continue
                effective_bbox_tolerance = max(
                    args.bbox_tolerance,
                    args.bbox_relative_tolerance * max(int(image_info["width"]), int(image_info["height"])),
                )
                bbox_errors, clipped = validate_bbox(
                    annotation.get("bbox_xyxy"),
                    int(image_info["width"]),
                    int(image_info["height"]),
                    effective_bbox_tolerance,
                )
                errors.extend(bbox_errors)
                if clipped:
                    clipped_bbox_count += 1
                    warnings.append("bbox_requires_within_tolerance_clipping")
                for score_name in ("grounding_score", "clip_score"):
                    if not is_finite_number(annotation.get(score_name)):
                        errors.append(f"invalid_{score_name}")
            for annotation in temporal:
                if not isinstance(annotation, dict):
                    errors.append("invalid_temporal_annotation_schema")
                    continue
                core_id = str(annotation.get("matched_core_frame_id") or "")
                if core_id not in source_core_ids:
                    errors.append("temporal_core_frame_id_mismatch")
                timestamp = annotation.get("timestamp_sec")
                if not is_finite_number(timestamp):
                    errors.append("invalid_temporal_timestamp")
                elif duration > 0 and (float(timestamp) < -args.timestamp_tolerance or float(timestamp) > duration + args.timestamp_tolerance):
                    errors.append("temporal_timestamp_out_of_range")
                if not is_finite_number(annotation.get("bge_score")):
                    errors.append("invalid_bge_score")

            errors = sorted(set(errors))
            warnings = sorted(set(warnings))
            issue_set = set(quality["issues"])
            answer_candidate = not errors and not ANSWER_BLOCKING_ISSUES.intersection(issue_set)
            evidence_candidate = answer_candidate and not EVIDENCE_BLOCKING_ISSUES.intersection(issue_set)
            row = {
                "id": global_id,
                "sample_id": sample_id,
                "qa_id": qa_id,
                "source": manifest_row.get("source"),
                "video": {
                    "path": video_paths.get(sample_id),
                    "duration_sec": duration,
                    "width": media.get("width") or manifest_row.get("width"),
                    "height": media.get("height") or manifest_row.get("height"),
                    "media_audit": media,
                },
                "question": qa.get("question"),
                "answer": qa.get("answer"),
                "task": qa.get("task"),
                "reasoning_axis": qa.get("reasoning_axis"),
                "reasoning_steps": qa.get("reasoning_steps") or [],
                "evidence_summary": qa.get("evidence_summary"),
                "source_caption_group_id": qa.get("source_caption_group_id"),
                "source_core_frame_ids": sorted(source_core_ids),
                "evidence_frames": evidence_frames,
                "multimodal_cot": multimodal_cot,
                "models": step3.get("generation") or {},
                "benchmark_ref": selected_benchmark_fields(manifest_row),
                "quality": quality,
                "integrity": {"errors": errors, "warnings": warnings},
                "answer_eval_candidate": answer_candidate,
                "evidence_clean_candidate": evidence_candidate,
            }
            rows.append(row)

    rows.sort(key=lambda row: (row["sample_id"], row["qa_id"]))
    if len(rows) != args.expected_qa:
        global_errors.append(f"qa_count:{len(rows)}!={args.expected_qa}")
    shallow_count = sum("shallow_question" in row["quality"]["issues"] for row in rows)
    if shallow_count != args.expected_shallow:
        global_errors.append(f"shallow_count:{shallow_count}!={args.expected_shallow}")

    row_error_count = sum(bool(row["integrity"]["errors"]) for row in rows)
    media_error_count = sum(bool(result.get("errors")) for result in media_results.values())
    answer_candidates = [row for row in rows if row["answer_eval_candidate"]]
    evidence_candidates = [row for row in rows if row["evidence_clean_candidate"]]
    review_queue = build_review_queue(rows, args.review_clean_total)

    paths = {
        "canonical_all": output_dir / "canonical_all.jsonl",
        "answer_candidates": output_dir / "answer_eval_candidates.jsonl",
        "evidence_candidates": output_dir / "evidence_clean_candidates.jsonl",
        "review_queue": output_dir / "semantic_review_queue.jsonl",
        "decision_template": output_dir / "semantic_review_decisions.template.jsonl",
        "media_audit": output_dir / "media_audit.json",
    }
    write_jsonl(paths["canonical_all"], rows)
    write_jsonl(paths["answer_candidates"], answer_candidates)
    write_jsonl(paths["evidence_candidates"], evidence_candidates)
    write_jsonl(paths["review_queue"], review_queue)
    decision_template = [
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
            "quality_issues": row["quality"]["issues"],
            "recommended_status": "quarantine"
            if "shallow_question" in row["quality"]["issues"] or row["integrity"]["errors"]
            else "review",
        }
        for row in review_queue
    ]
    write_jsonl(paths["decision_template"], decision_template)
    write_json(paths["media_audit"], media_results)

    hard_gate_pass = not global_errors and row_error_count == 0 and media_error_count == 0
    summary = {
        "schema_version": "videoespresso_eval_audit_v1",
        "delivery_root": str(delivery_root),
        "completed_manifest": str(manifest_path),
        "media_check": args.media_check,
        "counts": {
            "samples": len(manifest_map),
            "qa_all": len(rows),
            "qa_shallow": shallow_count,
            "answer_eval_candidates": len(answer_candidates),
            "answer_eval_candidate_videos": len({row["sample_id"] for row in answer_candidates}),
            "evidence_clean_candidates": len(evidence_candidates),
            "evidence_clean_candidate_videos": len({row["sample_id"] for row in evidence_candidates}),
            "review_queue": len(review_queue),
            "review_flagged": sum(row["review_reason"] == "quality_or_integrity_flag" for row in review_queue),
            "review_stratified_clean": sum(
                row["review_reason"] == "deterministic_stratified_clean_sample" for row in review_queue
            ),
            "rows_with_integrity_errors": row_error_count,
            "videos_with_media_errors": media_error_count,
            "unique_evidence_frames": len(image_cache),
            "bbox_annotations_requiring_tolerance_clipping": clipped_bbox_count,
        },
        "quality_issue_counts": issue_counts(rows),
        "global_errors": sorted(set(global_errors)),
        "hard_gate_pass": hard_gate_pass,
        "semantic_gate_status": "pending",
        "quality_gate_pass": False,
        "artifacts": {
            name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()
        },
    }
    write_json(output_dir / "audit_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if hard_gate_pass else 2


if __name__ == "__main__":
    sys.exit(main())

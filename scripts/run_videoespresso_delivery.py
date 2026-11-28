from __future__ import annotations

import argparse
import json
import traceback
from collections import Counter
from pathlib import Path
import sys
from typing import Any

import ray

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from videoespresso_pipeline import (  # noqa: E402
    DEFAULT_PREDICTED_TASK_SLOTS,
    TASK_MODE_PREDICTED_TASK,
    _cached_artifact_matches_task_mode,
    cleanup_runtime,
    run_step1,
    run_step2,
    run_step3,
    score,
    write_json,
)


QWEN_VIDEOESPRESSO_SYSTEM_PROMPT = (
    "You are a video reasoning assistant. Use the ordered core-frame images, "
    "frame captions, and grounded evidence to reason about the video. "
    "Return concise evidence first, then the final answer."
)
QWEN_VIDEOESPRESSO_STAGE1_SYSTEM_PROMPT = (
    "You are a video evidence extraction assistant. Use the ordered core-frame "
    "images and captions to generate grounded multimodal evidence only."
)
QWEN_VIDEOESPRESSO_STAGE2_SYSTEM_PROMPT = (
    "You are a video reasoning assistant. Use the ordered core-frame images, "
    "frame captions, and provided evidence to answer the question."
)


def _sample_paths(output_root: Path, sample_id: str) -> dict[str, Path]:
    sample_dir = output_root / sample_id
    return {
        "sample_dir": sample_dir,
        "step1": sample_dir / f"{sample_id}_step1_caption_groups_compact.json",
        "step2": sample_dir / f"{sample_id}_step2_qa_filtered_compact.json",
        "step2_quality": sample_dir / f"{sample_id}_step2_quality_report.json",
        "step3": sample_dir / f"{sample_id}_step3_multimodal_cot_compact.json",
        "step3_quality": sample_dir / f"{sample_id}_step3_quality_report.json",
        "failure": sample_dir / "failure.json",
        "failure_step3": sample_dir / "failure_step3.json",
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL input does not exist: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row must be an object at {path}:{line_no}")
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _run_step1_cached(
    manifest_item: dict[str, Any],
    output_root: Path,
    device_preference: str,
    force: bool,
) -> dict[str, Any]:
    sample_id = str(manifest_item["sample_id"])
    paths = _sample_paths(output_root, sample_id)
    if paths["step1"].is_file() and not force:
        return _load_json(paths["step1"])

    print(f"[{sample_id}] Step1 caption-group construction", flush=True)
    ray.init(ignore_reinit_error=True, include_dashboard=False, logging_level="ERROR")
    try:
        step1 = run_step1(
            manifest_item,
            output_root,
            device_preference=device_preference,
        )
    finally:
        ray.shutdown()
        cleanup_runtime()
    write_json(paths["step1"], step1)
    return step1


def _run_step2_cached(
    manifest_item: dict[str, Any],
    step1: dict[str, Any],
    output_root: Path,
    task_mode: str,
    predicted_task_slots: int,
    force: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sample_id = str(manifest_item["sample_id"])
    paths = _sample_paths(output_root, sample_id)
    if paths["step2"].is_file() and paths["step2_quality"].is_file() and not force:
        cached_step2 = _load_json(paths["step2"])
        if _cached_artifact_matches_task_mode(cached_step2, task_mode):
            return cached_step2, _load_json(paths["step2_quality"])

    print(f"[{sample_id}] Step2 QA generation/filtering", flush=True)
    step2 = run_step2(
        manifest_item,
        step1,
        task_mode=task_mode,
        predicted_task_slots=predicted_task_slots,
    )
    write_json(paths["step2"], step2)
    step2_quality = score(step2)
    write_json(paths["step2_quality"], step2_quality)
    cleanup_runtime()
    return step2, step2_quality


def run_chunk(args: argparse.Namespace) -> int:
    manifest = _load_json(args.manifest)
    selected = manifest[args.start : args.end if args.end is not None else None]
    failures = []
    completed = 0
    for item in selected:
        sample_id = str(item.get("sample_id"))
        paths = _sample_paths(args.output_root, sample_id)
        try:
            if not Path(str(item.get("local_video_path") or "")).is_file():
                raise FileNotFoundError(
                    f"local_video_path does not exist: {item.get('local_video_path')}"
                )
            step1 = _run_step1_cached(
                item,
                args.output_root,
                device_preference=args.device_preference,
                force=args.force_step1,
            )
            _run_step2_cached(
                item,
                step1,
                args.output_root,
                task_mode=args.task_mode,
                predicted_task_slots=args.predicted_task_slots,
                force=args.force_step2,
            )
            if paths["failure"].is_file():
                paths["failure"].unlink()
            completed += 1
            print(f"[{sample_id}] OK", flush=True)
        except Exception as exc:
            failure = {
                "sample_id": sample_id,
                "bench_index": item.get("bench_index"),
                "source": item.get("source"),
                "video_path": item.get("video_path"),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            write_json(paths["failure"], failure)
            failures.append(failure)
            print(f"[{sample_id}] FAILED {type(exc).__name__}: {exc}", flush=True)
            cleanup_runtime()
            ray.shutdown()

    chunk_report = {
        "manifest": str(args.manifest),
        "output_root": str(args.output_root),
        "start": args.start,
        "end": args.end,
        "requested": len(selected),
        "completed": completed,
        "failed": len(failures),
        "failures": failures,
    }
    report_name = f"chunk_{args.start:04d}_{(args.end if args.end is not None else len(manifest)):04d}_report.json"
    write_json(args.output_root / report_name, chunk_report)
    print(json.dumps(chunk_report, ensure_ascii=False), flush=True)
    return 0 if not failures else 1


def _run_step3_cached(
    step2: dict[str, Any],
    output_root: Path,
    sample_id: str,
    device_preference: str,
    force: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = _sample_paths(output_root, sample_id)
    if paths["step3"].is_file() and paths["step3_quality"].is_file() and not force:
        return _load_json(paths["step3"]), _load_json(paths["step3_quality"])

    print(f"[{sample_id}] Step3 multimodal CoT annotation", flush=True)
    step3 = run_step3(step2, device_preference=device_preference)
    write_json(paths["step3"], step3)
    step3_quality = score(step3)
    write_json(paths["step3_quality"], step3_quality)
    cleanup_runtime()
    return step3, step3_quality


def run_step3_chunk(args: argparse.Namespace) -> int:
    manifest = _load_json(args.manifest)
    selected = manifest[args.start : args.end if args.end is not None else None]
    failures = []
    completed = 0
    for item in selected:
        sample_id = str(item.get("sample_id"))
        paths = _sample_paths(args.output_root, sample_id)
        try:
            if not paths["step2"].is_file():
                raise FileNotFoundError(f"Missing Step2 artifact: {paths['step2']}")
            step2 = _load_json(paths["step2"])
            _run_step3_cached(
                step2,
                args.output_root,
                sample_id=sample_id,
                device_preference=args.device_preference,
                force=args.force_step3,
            )
            if paths["failure_step3"].is_file():
                paths["failure_step3"].unlink()
            completed += 1
            print(f"[{sample_id}] Step3 OK", flush=True)
        except Exception as exc:
            failure = {
                "sample_id": sample_id,
                "bench_index": item.get("bench_index"),
                "source": item.get("source"),
                "video_path": item.get("video_path"),
                "stage": "step3",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            write_json(paths["failure_step3"], failure)
            failures.append(failure)
            print(f"[{sample_id}] Step3 FAILED {type(exc).__name__}: {exc}", flush=True)
            cleanup_runtime()

    chunk_report = {
        "manifest": str(args.manifest),
        "output_root": str(args.output_root),
        "stage": "step3",
        "start": args.start,
        "end": args.end,
        "requested": len(selected),
        "completed": completed,
        "failed": len(failures),
        "failures": failures,
    }
    report_name = (
        "step3_chunk_"
        f"{args.start:04d}_{(args.end if args.end is not None else len(manifest)):04d}"
        "_report.json"
    )
    write_json(args.output_root / report_name, chunk_report)
    print(json.dumps(chunk_report, ensure_ascii=False), flush=True)
    return 0 if not failures else 1


def _quality_issues(quality: dict[str, Any]) -> dict[str, int]:
    summary = quality.get("summary") if isinstance(quality, dict) else None
    issues = summary.get("issue_counts") if isinstance(summary, dict) else None
    return {str(k): int(v) for k, v in (issues or {}).items()}


def aggregate(args: argparse.Namespace) -> int:
    manifest = _load_json(args.manifest)
    completed_samples = []
    failures = []
    issue_counts = Counter()
    issue_sample_counts = Counter()
    task_distribution = Counter()
    axis_distribution = Counter()
    scope_distribution = Counter()
    selection_source_distribution = Counter()
    evidence_frame_distribution = Counter()
    high_level_tasks = {"Causal Analysis", "Theme Analysis", "Influence Analysis", "Role Analysis"}
    high_level_count = 0
    qa_count = 0
    bad_evidence_item_count = 0

    for item in manifest:
        sample_id = str(item.get("sample_id"))
        paths = _sample_paths(args.output_root, sample_id)
        if paths["failure"].is_file():
            failures.append(_load_json(paths["failure"]))
            continue
        if not paths["step2"].is_file() or not paths["step2_quality"].is_file():
            failures.append(
                {
                    "sample_id": sample_id,
                    "error_type": "MissingArtifact",
                    "error": "Missing step2 or step2_quality artifact.",
                }
            )
            continue

        step2 = _load_json(paths["step2"])
        quality = _load_json(paths["step2_quality"])
        qa_items = [qa for qa in step2.get("qa_items") or [] if isinstance(qa, dict)]
        qa_count += len(qa_items)
        generation = step2.get("generation") if isinstance(step2.get("generation"), dict) else {}
        selection_source_distribution[str(generation.get("task_selection_source") or "unknown")] += 1
        for qa in qa_items:
            task = str(qa.get("task") or "")
            axis = str(qa.get("reasoning_axis") or "")
            scope = str(qa.get("reasoning_scope") or "local_grounded")
            task_distribution[task] += 1
            axis_distribution[axis] += 1
            scope_distribution[scope] += 1
            if task in high_level_tasks:
                high_level_count += 1
            evidence_ids = [
                str(value)
                for value in (qa.get("source_core_frame_ids") or qa.get("evidence_frames") or [])
                if str(value)
            ]
            evidence_frame_distribution[len(set(evidence_ids))] += 1
            if len(set(evidence_ids)) < 2:
                bad_evidence_item_count += 1
        issues = _quality_issues(quality)
        issue_counts.update(issues)
        for issue, count in issues.items():
            if count:
                issue_sample_counts[issue] += 1
        completed_samples.append(sample_id)

    report = {
        "manifest": str(args.manifest),
        "output_root": str(args.output_root),
        "requested_samples": len(manifest),
        "completed_samples": len(completed_samples),
        "failed_or_missing_samples": len(failures),
        "qa_items": qa_count,
        "bad_evidence_item_count": bad_evidence_item_count,
        "high_level_task_count": high_level_count,
        "high_level_task_ratio": round(high_level_count / qa_count, 4) if qa_count else 0.0,
        "task_distribution": dict(sorted(task_distribution.items())),
        "reasoning_axis_distribution": dict(sorted(axis_distribution.items())),
        "reasoning_scope_distribution": dict(sorted(scope_distribution.items())),
        "task_selection_source_distribution": dict(sorted(selection_source_distribution.items())),
        "evidence_frame_count_distribution": {
            str(key): value for key, value in sorted(evidence_frame_distribution.items())
        },
        "issue_counts": dict(sorted(issue_counts.items())),
        "issue_sample_counts": dict(sorted(issue_sample_counts.items())),
        "failures": failures,
    }
    write_json(args.output_root / "delivery_500_step2_quality_report.json", report)

    md_lines = [
        "# VideoEspresso 500 Delivery Step2 Quality Report",
        "",
        f"- requested_samples: {report['requested_samples']}",
        f"- completed_samples: {report['completed_samples']}",
        f"- failed_or_missing_samples: {report['failed_or_missing_samples']}",
        f"- qa_items: {report['qa_items']}",
        f"- bad_evidence_item_count: {report['bad_evidence_item_count']}",
        f"- high_level_task_count: {report['high_level_task_count']}",
        f"- high_level_task_ratio: {report['high_level_task_ratio']}",
        "",
        "## Issue Counts",
        "| issue | count | sample_count |",
        "| --- | ---: | ---: |",
    ]
    for issue, count in report["issue_counts"].items():
        md_lines.append(
            f"| {issue} | {count} | {report['issue_sample_counts'].get(issue, 0)} |"
        )
    md_lines.extend(["", "## Task Distribution", "| task | count |", "| --- | ---: |"])
    for task, count in report["task_distribution"].items():
        md_lines.append(f"| {task} | {count} |")
    md_lines.extend(["", "## Reasoning Axis Distribution", "| axis | count |", "| --- | ---: |"])
    for axis, count in report["reasoning_axis_distribution"].items():
        md_lines.append(f"| {axis} | {count} |")
    md_lines.extend(["", "## Reasoning Scope Distribution", "| scope | count |", "| --- | ---: |"])
    for scope, count in report["reasoning_scope_distribution"].items():
        md_lines.append(f"| {scope} | {count} |")
    md_lines.extend(["", "## Evidence Frame Count Distribution", "| frame_count | qa_count |", "| ---: | ---: |"])
    for frame_count, count in report["evidence_frame_count_distribution"].items():
        md_lines.append(f"| {frame_count} | {count} |")
    (args.output_root / "delivery_500_step2_quality_report.md").write_text(
        "\n".join(md_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if not failures else 1


def aggregate_step3(args: argparse.Namespace) -> int:
    manifest = _load_json(args.manifest)
    completed_samples = []
    failures = []
    issue_counts = Counter()
    issue_sample_counts = Counter()
    task_distribution = Counter()
    axis_distribution = Counter()
    scope_distribution = Counter()
    evidence_frame_distribution = Counter()
    qa_count = 0
    core_frame_count = 0
    spatial_count = 0
    temporal_count = 0
    bad_evidence_item_count = 0

    for item in manifest:
        sample_id = str(item.get("sample_id"))
        paths = _sample_paths(args.output_root, sample_id)
        if paths["failure_step3"].is_file():
            failures.append(_load_json(paths["failure_step3"]))
            continue
        if not paths["step3"].is_file() or not paths["step3_quality"].is_file():
            failures.append(
                {
                    "sample_id": sample_id,
                    "stage": "step3",
                    "error_type": "MissingArtifact",
                    "error": "Missing step3 or step3_quality artifact.",
                }
            )
            continue

        step3 = _load_json(paths["step3"])
        quality = _load_json(paths["step3_quality"])
        counts = step3.get("counts") if isinstance(step3.get("counts"), dict) else {}
        qa_items = [qa for qa in step3.get("qa_items") or [] if isinstance(qa, dict)]
        qa_count += len(qa_items)
        core_frame_count += int(counts.get("core_frames") or 0)
        spatial_count += int(counts.get("spatial_annotations") or 0)
        temporal_count += int(counts.get("temporal_annotations") or 0)
        for qa in qa_items:
            task_distribution[str(qa.get("task") or "")] += 1
            axis_distribution[str(qa.get("reasoning_axis") or "")] += 1
            scope_distribution[str(qa.get("reasoning_scope") or "local_grounded")] += 1
            evidence_ids = [
                str(value)
                for value in (qa.get("source_core_frame_ids") or [])
                if str(value)
            ]
            evidence_frame_distribution[len(set(evidence_ids))] += 1
            if len(set(evidence_ids)) < 2:
                bad_evidence_item_count += 1
        issues = _quality_issues(quality)
        issue_counts.update(issues)
        for issue, count in issues.items():
            if count:
                issue_sample_counts[issue] += 1
        completed_samples.append(sample_id)

    report = {
        "manifest": str(args.manifest),
        "output_root": str(args.output_root),
        "stage": "step3",
        "requested_samples": len(manifest),
        "completed_samples": len(completed_samples),
        "failed_or_missing_samples": len(failures),
        "qa_items": qa_count,
        "core_frames": core_frame_count,
        "spatial_annotations": spatial_count,
        "temporal_annotations": temporal_count,
        "bad_evidence_item_count": bad_evidence_item_count,
        "task_distribution": dict(sorted(task_distribution.items())),
        "reasoning_axis_distribution": dict(sorted(axis_distribution.items())),
        "reasoning_scope_distribution": dict(sorted(scope_distribution.items())),
        "evidence_frame_count_distribution": {
            str(key): value for key, value in sorted(evidence_frame_distribution.items())
        },
        "issue_counts": dict(sorted(issue_counts.items())),
        "issue_sample_counts": dict(sorted(issue_sample_counts.items())),
        "failures": failures,
    }
    write_json(args.output_root / "delivery_500_step3_quality_report.json", report)

    md_lines = [
        "# VideoEspresso 500 Delivery Step3 Quality Report",
        "",
        f"- requested_samples: {report['requested_samples']}",
        f"- completed_samples: {report['completed_samples']}",
        f"- failed_or_missing_samples: {report['failed_or_missing_samples']}",
        f"- qa_items: {report['qa_items']}",
        f"- core_frames: {report['core_frames']}",
        f"- spatial_annotations: {report['spatial_annotations']}",
        f"- temporal_annotations: {report['temporal_annotations']}",
        f"- bad_evidence_item_count: {report['bad_evidence_item_count']}",
        "",
        "## Issue Counts",
        "| issue | count | sample_count |",
        "| --- | ---: | ---: |",
    ]
    for issue, count in report["issue_counts"].items():
        md_lines.append(
            f"| {issue} | {count} | {report['issue_sample_counts'].get(issue, 0)} |"
        )
    md_lines.extend(["", "## Task Distribution", "| task | count |", "| --- | ---: |"])
    for task, count in report["task_distribution"].items():
        md_lines.append(f"| {task} | {count} |")
    md_lines.extend(["", "## Reasoning Axis Distribution", "| axis | count |", "| --- | ---: |"])
    for axis, count in report["reasoning_axis_distribution"].items():
        md_lines.append(f"| {axis} | {count} |")
    md_lines.extend(["", "## Reasoning Scope Distribution", "| scope | count |", "| --- | ---: |"])
    for scope, count in report["reasoning_scope_distribution"].items():
        md_lines.append(f"| {scope} | {count} |")
    md_lines.extend(["", "## Evidence Frame Count Distribution", "| frame_count | qa_count |", "| ---: | ---: |"])
    for frame_count, count in report["evidence_frame_count_distribution"].items():
        md_lines.append(f"| {frame_count} | {count} |")
    (args.output_root / "delivery_500_step3_quality_report.md").write_text(
        "\n".join(md_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if not failures else 1


def export_step3_jsonl(args: argparse.Namespace) -> int:
    rows = [
        json.loads(line)
        for line in args.source_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    step3_cache: dict[str, dict[str, Any]] = {}
    exported_rows = []
    missing = []
    spatial_count = 0
    temporal_count = 0
    rows_missing_spatial = 0
    rows_missing_temporal = 0

    for row_index, row in enumerate(rows, start=1):
        sample_id = str(row.get("sample_id") or "").strip()
        qa_id = str(row.get("qa_id") or "").strip()
        if not sample_id or not qa_id:
            missing.append(
                {
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "qa_id": qa_id,
                    "error": "source JSONL row is missing sample_id or qa_id.",
                }
            )
            continue
        if sample_id not in step3_cache:
            step3_path = _sample_paths(args.output_root, sample_id)["step3"]
            if not step3_path.is_file():
                missing.append(
                    {
                        "row_index": row_index,
                        "sample_id": sample_id,
                        "qa_id": qa_id,
                        "error": f"Missing Step3 artifact: {step3_path}",
                    }
                )
                continue
            step3_cache[sample_id] = _load_json(step3_path)
        step3 = step3_cache[sample_id]
        qa_by_id = {
            str(item.get("id") or ""): item
            for item in step3.get("qa_items") or []
            if isinstance(item, dict)
        }
        step3_qa = qa_by_id.get(qa_id)
        if not step3_qa:
            missing.append(
                {
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "qa_id": qa_id,
                    "error": "Step3 artifact does not contain requested qa_id.",
                }
            )
            continue
        multimodal_cot = step3_qa.get("multimodal_cot")
        if not isinstance(multimodal_cot, dict):
            missing.append(
                {
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "qa_id": qa_id,
                    "error": "Step3 qa_item is missing multimodal_cot.",
                }
            )
            continue

        spatial_annotations = multimodal_cot.get("spatial_annotations") or []
        temporal_annotations = multimodal_cot.get("temporal_annotations") or []
        spatial_count += len(spatial_annotations)
        temporal_count += len(temporal_annotations)
        if not spatial_annotations:
            rows_missing_spatial += 1
        if not temporal_annotations:
            rows_missing_temporal += 1

        generation = step3.get("generation") if isinstance(step3.get("generation"), dict) else {}
        models = dict(row.get("models") or {})
        model_fields = {
            "multimodal_cot": generation.get("multimodal_cot_model"),
            "grounding_dino": generation.get("grounding_dino_model_path"),
            "clip": generation.get("clip_model_path"),
            "temporal_embedding": generation.get("temporal_embedding_model_path"),
        }
        models.update({key: value for key, value in model_fields.items() if value})

        exported_rows.append(
            {
                **row,
                "source_core_frame_ids": step3_qa.get("source_core_frame_ids") or [],
                "evidence_frames": step3_qa.get("evidence_frames") or [],
                "multimodal_cot": multimodal_cot,
                "models": models,
                "step3_schema_version": step3.get("schema_version"),
            }
        )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in exported_rows)
        + ("\n" if exported_rows else ""),
        encoding="utf-8",
    )
    report = {
        "source_jsonl": str(args.source_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "rows": len(exported_rows),
        "source_rows": len(rows),
        "samples": len({row.get("sample_id") for row in exported_rows}),
        "missing_rows": len(missing),
        "spatial_annotations": spatial_count,
        "temporal_annotations": temporal_count,
        "rows_missing_spatial": rows_missing_spatial,
        "rows_missing_temporal": rows_missing_temporal,
        "missing": missing,
    }
    report_path = args.output_jsonl.with_suffix(".report.json")
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if not missing else 1


def _validated_evidence_frames(row: dict[str, Any]) -> list[dict[str, Any]]:
    row_id = str(row.get("id") or "<unknown>")
    frames = row.get("evidence_frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Row {row_id} is missing non-empty evidence_frames.")

    validated = []
    for index, frame in enumerate(frames, start=1):
        if not isinstance(frame, dict):
            raise ValueError(f"Row {row_id} evidence_frames[{index}] must be an object.")
        core_frame_id = str(frame.get("core_frame_id") or "").strip()
        frame_path = str(frame.get("frame_path") or "").strip()
        caption = str(frame.get("caption") or "").strip()
        if not core_frame_id:
            raise ValueError(f"Row {row_id} evidence frame {index} is missing core_frame_id.")
        if not frame_path:
            raise ValueError(f"Row {row_id} evidence frame {index} is missing frame_path.")
        if not Path(frame_path).is_file():
            raise FileNotFoundError(f"Row {row_id} evidence frame does not exist: {frame_path}")
        if not caption:
            raise ValueError(f"Row {row_id} evidence frame {index} is missing caption.")
        validated.append({**frame, "core_frame_id": core_frame_id, "frame_path": frame_path, "caption": caption})
    return validated


def _multimodal_cot(row: dict[str, Any]) -> dict[str, Any]:
    row_id = str(row.get("id") or "<unknown>")
    value = row.get("multimodal_cot")
    if not isinstance(value, dict):
        raise ValueError(f"Row {row_id} is missing multimodal_cot.")
    return value


_IMAGE_SIZE_CACHE: dict[str, tuple[int, int]] = {}


def _image_size(frame_path: str) -> tuple[int, int]:
    if frame_path in _IMAGE_SIZE_CACHE:
        return _IMAGE_SIZE_CACHE[frame_path]
    from PIL import Image

    with Image.open(frame_path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions for {frame_path}: {width}x{height}")
    _IMAGE_SIZE_CACHE[frame_path] = (width, height)
    return width, height


def _normalize_videoespresso_box(bbox_xyxy: Any, frame_path: str) -> list[int]:
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        raise ValueError(f"bbox_xyxy must contain four numbers for frame {frame_path}: {bbox_xyxy}")
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox_xyxy contains non-numeric values for frame {frame_path}: {bbox_xyxy}") from exc
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox_xyxy must have positive area for frame {frame_path}: {bbox_xyxy}")

    width, height = _image_size(frame_path)
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox_xyxy collapses after clamping for frame {frame_path}: {bbox_xyxy}")

    return [
        int(round(x1 / width * 1000)),
        int(round(x2 / width * 1000)),
        int(round(y1 / height * 1000)),
        int(round(y2 / height * 1000)),
    ]


def _add_unique(values: list[str], value: str) -> None:
    if value and value not in values:
        values.append(value)


def _key_items_by_image(
    frames: list[dict[str, Any]],
    multimodal_cot: dict[str, Any],
) -> list[list[str]]:
    core_to_index = {
        str(frame["core_frame_id"]): index
        for index, frame in enumerate(frames)
    }
    caption_to_core = {
        str(frame.get("caption_frame_id")): str(frame["core_frame_id"])
        for frame in frames
        if frame.get("caption_frame_id")
    }
    key_items = [[] for _ in frames]
    text_evidence = multimodal_cot.get("text_evidence")
    text_key_items = []
    if isinstance(text_evidence, dict) and isinstance(text_evidence.get("key_items"), list):
        text_key_items = text_evidence["key_items"]

    for item in text_key_items:
        if not isinstance(item, dict):
            continue
        phrase = str(item.get("phrase") or "").strip()
        if not phrase:
            continue
        core_ids = [str(value) for value in item.get("core_frame_ids") or [] if str(value)]
        caption_ids = [str(value) for value in item.get("caption_frame_ids") or [] if str(value)]
        core_ids.extend(caption_to_core[caption_id] for caption_id in caption_ids if caption_id in caption_to_core)
        for core_frame_id in dict.fromkeys(core_ids):
            if core_frame_id in core_to_index:
                _add_unique(key_items[core_to_index[core_frame_id]], phrase)

    for annotation in multimodal_cot.get("spatial_annotations") or []:
        if not isinstance(annotation, dict):
            continue
        phrase = str(annotation.get("phrase") or "").strip()
        core_frame_id = str(annotation.get("core_frame_id") or "").strip()
        if phrase and core_frame_id in core_to_index:
            _add_unique(key_items[core_to_index[core_frame_id]], phrase)

    return key_items


def _grounded_evidence_text(
    row: dict[str, Any],
    frames: list[dict[str, Any]],
    multimodal_cot: dict[str, Any],
    max_boxes_per_phrase: int,
) -> str:
    if max_boxes_per_phrase < 1:
        raise ValueError("max_boxes_per_phrase must be >= 1")
    row_id = str(row.get("id") or "<unknown>")
    core_to_frame = {str(frame["core_frame_id"]): frame for frame in frames}
    core_to_image_no = {
        str(frame["core_frame_id"]): index
        for index, frame in enumerate(frames, start=1)
    }
    text_evidence = multimodal_cot.get("text_evidence")
    evidence = ""
    if isinstance(text_evidence, dict):
        evidence = str(text_evidence.get("evidence") or "").strip()
    if not evidence:
        evidence = str(row.get("evidence_summary") or "").strip()
    if not evidence:
        raise ValueError(f"Row {row_id} is missing text evidence.")

    grouped_boxes: dict[tuple[int, str], list[list[int]]] = {}
    for annotation in multimodal_cot.get("spatial_annotations") or []:
        if not isinstance(annotation, dict):
            continue
        phrase = str(annotation.get("phrase") or "").strip()
        core_frame_id = str(annotation.get("core_frame_id") or "").strip()
        if not phrase:
            raise ValueError(f"Row {row_id} spatial annotation is missing phrase.")
        if core_frame_id not in core_to_frame:
            raise ValueError(
                f"Row {row_id} spatial annotation references non-evidence core frame: {core_frame_id}"
            )
        image_no = core_to_image_no[core_frame_id]
        key = (image_no, phrase)
        boxes = grouped_boxes.setdefault(key, [])
        if len(boxes) >= max_boxes_per_phrase:
            continue
        frame_path = str(annotation.get("frame_path") or core_to_frame[core_frame_id]["frame_path"])
        if not Path(frame_path).is_file():
            raise FileNotFoundError(f"Row {row_id} spatial frame does not exist: {frame_path}")
        boxes.append(_normalize_videoespresso_box(annotation.get("bbox_xyxy"), frame_path))

    if not grouped_boxes:
        return evidence

    visual_chunks = []
    for (image_no, phrase), boxes in sorted(grouped_boxes.items(), key=lambda item: (item[0][0], item[0][1])):
        visual_chunks.append(
            f"<obj_start>{phrase} in image {image_no}<obj_end>"
            f"<box_start>{json.dumps(boxes, ensure_ascii=False)}<box_end>"
        )
    return f"{evidence} Visual grounding: {'; '.join(visual_chunks)}."


def build_videoespresso_training_row(
    row: dict[str, Any],
    max_boxes_per_phrase: int = 5,
) -> dict[str, Any]:
    frames = _validated_evidence_frames(row)
    multimodal_cot = _multimodal_cot(row)
    video = row.get("video") if isinstance(row.get("video"), dict) else {}
    video_path = str(video.get("local_video_path") or video.get("video_path") or row.get("video_path") or "").strip()
    if not video_path:
        raise ValueError(f"Row {row.get('id') or '<unknown>'} is missing video_path.")

    metadata_evidence_frames = [
        {
            "core_frame_id": frame.get("core_frame_id"),
            "caption_frame_id": frame.get("caption_frame_id"),
            "frame_path": frame.get("frame_path"),
            "timestamp_sec": frame.get("timestamp_sec"),
            "frame_index": frame.get("frame_index"),
        }
        for frame in frames
    ]
    return {
        "id": row.get("id"),
        "path": [str(frame["frame_path"]) for frame in frames],
        "caption": [str(frame["caption"]) for frame in frames],
        "question": str(row.get("question") or "").strip(),
        "answer": str(row.get("answer") or "").strip(),
        "key_item": _key_items_by_image(frames, multimodal_cot),
        "evidence": _grounded_evidence_text(row, frames, multimodal_cot, max_boxes_per_phrase),
        "task": str(row.get("task") or "").strip(),
        "video_path": video_path,
        "metadata": {
            "format": "videoespresso_train_multi_image_like",
            "sample_id": row.get("sample_id"),
            "qa_id": row.get("qa_id"),
            "reasoning_axis": row.get("reasoning_axis"),
            "reasoning_scope": row.get("reasoning_scope") or "local_grounded",
            "source_caption_group_id": row.get("source_caption_group_id"),
            "source_core_frame_ids": row.get("source_core_frame_ids")
            or [frame["core_frame_id"] for frame in frames],
            "evidence_frames": metadata_evidence_frames,
            "temporal_annotations": multimodal_cot.get("temporal_annotations") or [],
            "spatial_annotation_count": len(multimodal_cot.get("spatial_annotations") or []),
            "models": row.get("models") if isinstance(row.get("models"), dict) else {},
            "quality": row.get("quality") if isinstance(row.get("quality"), dict) else {},
            "benchmark_ref": row.get("benchmark_ref") if isinstance(row.get("benchmark_ref"), dict) else {},
            "original_video_path": video.get("video_path"),
        },
    }


def _file_uri(path: str) -> str:
    if path.startswith("file://"):
        return path
    return Path(path).expanduser().resolve().as_uri()


def _format_qwen_user_text(training_row: dict[str, Any]) -> str:
    metadata = training_row.get("metadata") if isinstance(training_row.get("metadata"), dict) else {}
    evidence_frames = metadata.get("evidence_frames") if isinstance(metadata.get("evidence_frames"), list) else []
    lines = [
        "Use the ordered core-frame images and captions to answer the video reasoning question.",
        f"Task: {training_row.get('task')}",
    ]
    reasoning_axis = str(metadata.get("reasoning_axis") or "").strip()
    if reasoning_axis:
        lines.append(f"Reasoning axis: {reasoning_axis}")
    reasoning_scope = str(metadata.get("reasoning_scope") or "").strip()
    if reasoning_scope:
        lines.append(f"Reasoning scope: {reasoning_scope}")
    lines.append("Frame captions:")
    for index, caption in enumerate(training_row.get("caption") or [], start=1):
        frame_meta = evidence_frames[index - 1] if index - 1 < len(evidence_frames) else {}
        timestamp = frame_meta.get("timestamp_sec") if isinstance(frame_meta, dict) else None
        timestamp_text = ""
        if isinstance(timestamp, (int, float)):
            timestamp_text = f", t={timestamp:.3f}s"
        lines.append(f"Image {index}{timestamp_text}: {caption}")
    lines.extend(
        [
            f"Question: {training_row.get('question')}",
            "Provide grounded evidence first, then the final answer.",
        ]
    )
    return "\n".join(lines)


def _qwen_video_content(training_row: dict[str, Any]) -> dict[str, Any]:
    image_uris = [_file_uri(str(path)) for path in training_row.get("path") or []]
    if not image_uris:
        raise ValueError(f"Training row {training_row.get('id') or '<unknown>'} has no frame paths.")
    return {"type": "video", "video": image_uris, "fps": 1.0}


def _qwen_metadata(training_row: dict[str, Any], training_stage: str | None = None) -> dict[str, Any]:
    metadata = dict(training_row.get("metadata") if isinstance(training_row.get("metadata"), dict) else {})
    metadata["qwen_format"] = "typed_messages_video_frame_list"
    if training_stage is not None:
        metadata["training_stage"] = training_stage
    return metadata


def _format_qwen_stage1_user_text(training_row: dict[str, Any]) -> str:
    text = _format_qwen_user_text(training_row)
    return text.replace(
        "Use the ordered core-frame images and captions to answer the video reasoning question.",
        "Use the ordered core-frame images and captions to extract evidence for the video reasoning question.",
    ).replace(
        "Provide grounded evidence first, then the final answer.",
        "Please provide grounded evidence to help answer the question.",
    )


def _format_qwen_stage2_user_text(training_row: dict[str, Any]) -> str:
    evidence = str(training_row.get("evidence") or "").strip()
    if not evidence:
        raise ValueError(f"Training row {training_row.get('id') or '<unknown>'} is missing evidence.")
    text = _format_qwen_user_text(training_row)
    text = text.replace(
        "Use the ordered core-frame images and captions to answer the video reasoning question.",
        "Use the ordered core-frame images, captions, and evidence to answer the video reasoning question.",
    ).replace(
        "Provide grounded evidence first, then the final answer.",
        f"Evidence: {evidence}\nPlease answer the question with the help of evidence.",
    )
    return text


def build_qwen_sft_row(training_row: dict[str, Any]) -> dict[str, Any]:
    evidence = str(training_row.get("evidence") or "").strip()
    answer = str(training_row.get("answer") or "").strip()
    if not evidence or not answer:
        raise ValueError(f"Training row {training_row.get('id') or '<unknown>'} is missing evidence or answer.")
    return {
        "id": training_row.get("id"),
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": QWEN_VIDEOESPRESSO_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    _qwen_video_content(training_row),
                    {"type": "text", "text": _format_qwen_user_text(training_row)},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Evidence: {evidence}\nAnswer: {answer}"}],
            },
        ],
        "metadata": _qwen_metadata(training_row),
        "task": training_row.get("task"),
        "video_path": training_row.get("video_path"),
        "path": training_row.get("path") or [],
        "caption": training_row.get("caption") or [],
    }


def build_qwen_stage1_evidence_sft_row(training_row: dict[str, Any]) -> dict[str, Any]:
    evidence = str(training_row.get("evidence") or "").strip()
    if not evidence:
        raise ValueError(f"Training row {training_row.get('id') or '<unknown>'} is missing evidence.")
    return {
        "id": f"{training_row.get('id')}__stage1_evidence",
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": QWEN_VIDEOESPRESSO_STAGE1_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    _qwen_video_content(training_row),
                    {"type": "text", "text": _format_qwen_stage1_user_text(training_row)},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": evidence}],
            },
        ],
        "metadata": _qwen_metadata(training_row, "stage1_evidence_generation"),
        "task": training_row.get("task"),
        "video_path": training_row.get("video_path"),
        "path": training_row.get("path") or [],
        "caption": training_row.get("caption") or [],
    }


def build_qwen_stage2_answer_sft_row(training_row: dict[str, Any]) -> dict[str, Any]:
    answer = str(training_row.get("answer") or "").strip()
    if not answer:
        raise ValueError(f"Training row {training_row.get('id') or '<unknown>'} is missing answer.")
    return {
        "id": f"{training_row.get('id')}__stage2_answer",
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": QWEN_VIDEOESPRESSO_STAGE2_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    _qwen_video_content(training_row),
                    {"type": "text", "text": _format_qwen_stage2_user_text(training_row)},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            },
        ],
        "metadata": _qwen_metadata(training_row, "stage2_answer_generation"),
        "task": training_row.get("task"),
        "video_path": training_row.get("video_path"),
        "path": training_row.get("path") or [],
        "caption": training_row.get("caption") or [],
    }


def export_qwen_sft(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.input_jsonl)
    if args.limit is not None:
        rows = rows[: args.limit]

    original_rows: list[dict[str, Any]] = []
    qwen_rows: list[dict[str, Any]] = []
    missing = []
    task_distribution = Counter()
    rows_with_spatial_evidence = 0
    rows_with_temporal_evidence = 0
    spatial_annotations = 0
    temporal_annotations = 0

    for row_index, row in enumerate(rows, start=1):
        try:
            training_row = build_videoespresso_training_row(
                row,
                max_boxes_per_phrase=args.max_boxes_per_phrase,
            )
            qwen_row = build_qwen_sft_row(training_row)
        except Exception as exc:
            missing.append(
                {
                    "row_index": row_index,
                    "id": row.get("id"),
                    "sample_id": row.get("sample_id"),
                    "qa_id": row.get("qa_id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue

        original_rows.append(training_row)
        qwen_rows.append(qwen_row)
        task_distribution[str(training_row.get("task") or "")] += 1
        metadata = training_row.get("metadata") if isinstance(training_row.get("metadata"), dict) else {}
        spatial_count = int(metadata.get("spatial_annotation_count") or 0)
        temporal_count = len(metadata.get("temporal_annotations") or [])
        spatial_annotations += spatial_count
        temporal_annotations += temporal_count
        if spatial_count:
            rows_with_spatial_evidence += 1
        if temporal_count:
            rows_with_temporal_evidence += 1

    _write_jsonl(args.original_output, original_rows)
    _write_jsonl(args.qwen_output, qwen_rows)
    preview_rows = qwen_rows[:3]
    write_json(args.preview_output, preview_rows)
    report = {
        "input_jsonl": str(args.input_jsonl),
        "original_output": str(args.original_output),
        "qwen_output": str(args.qwen_output),
        "preview_output": str(args.preview_output),
        "source_rows": len(rows),
        "rows": len(original_rows),
        "qwen_rows": len(qwen_rows),
        "missing_rows": len(missing),
        "rows_with_spatial_evidence": rows_with_spatial_evidence,
        "rows_with_temporal_evidence": rows_with_temporal_evidence,
        "spatial_annotations": spatial_annotations,
        "temporal_annotations": temporal_annotations,
        "task_distribution": dict(sorted(task_distribution.items())),
        "missing": missing,
    }
    write_json(args.report_output, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if not missing else 1


def export_qwen_two_stage_sft(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.input_jsonl)
    if args.limit is not None:
        rows = rows[: args.limit]

    stage1_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []
    missing = []
    task_distribution = Counter()
    rows_with_spatial_evidence = 0
    rows_with_temporal_evidence = 0
    spatial_annotations = 0
    temporal_annotations = 0

    for row_index, row in enumerate(rows, start=1):
        try:
            training_row = build_videoespresso_training_row(
                row,
                max_boxes_per_phrase=args.max_boxes_per_phrase,
            )
            stage1_row = build_qwen_stage1_evidence_sft_row(training_row)
            stage2_row = build_qwen_stage2_answer_sft_row(training_row)
        except Exception as exc:
            missing.append(
                {
                    "row_index": row_index,
                    "id": row.get("id"),
                    "sample_id": row.get("sample_id"),
                    "qa_id": row.get("qa_id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue

        stage1_rows.append(stage1_row)
        stage2_rows.append(stage2_row)
        task_distribution[str(training_row.get("task") or "")] += 1
        metadata = training_row.get("metadata") if isinstance(training_row.get("metadata"), dict) else {}
        spatial_count = int(metadata.get("spatial_annotation_count") or 0)
        temporal_count = len(metadata.get("temporal_annotations") or [])
        spatial_annotations += spatial_count
        temporal_annotations += temporal_count
        if spatial_count:
            rows_with_spatial_evidence += 1
        if temporal_count:
            rows_with_temporal_evidence += 1

    _write_jsonl(args.stage1_output, stage1_rows)
    _write_jsonl(args.stage2_output, stage2_rows)
    write_json(args.preview_output, {"stage1": stage1_rows[:3], "stage2": stage2_rows[:3]})
    report = {
        "input_jsonl": str(args.input_jsonl),
        "stage1_output": str(args.stage1_output),
        "stage2_output": str(args.stage2_output),
        "preview_output": str(args.preview_output),
        "source_rows": len(rows),
        "rows": len(stage1_rows),
        "stage1_rows": len(stage1_rows),
        "stage2_rows": len(stage2_rows),
        "missing_rows": len(missing),
        "rows_with_spatial_evidence": rows_with_spatial_evidence,
        "rows_with_temporal_evidence": rows_with_temporal_evidence,
        "spatial_annotations": spatial_annotations,
        "temporal_annotations": temporal_annotations,
        "task_distribution": dict(sorted(task_distribution.items())),
        "missing": missing,
    }
    write_json(args.report_output, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if not missing else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run-chunk")
    run_parser.add_argument("--manifest", type=Path, required=True)
    run_parser.add_argument("--output-root", type=Path, required=True)
    run_parser.add_argument("--start", type=int, default=0)
    run_parser.add_argument("--end", type=int)
    run_parser.add_argument("--device-preference", default="auto")
    run_parser.add_argument("--task-mode", default=TASK_MODE_PREDICTED_TASK)
    run_parser.add_argument("--predicted-task-slots", type=int, default=DEFAULT_PREDICTED_TASK_SLOTS)
    run_parser.add_argument("--force-step1", action="store_true")
    run_parser.add_argument("--force-step2", action="store_true")
    run_parser.set_defaults(func=run_chunk)

    step3_parser = subparsers.add_parser("run-step3-chunk")
    step3_parser.add_argument("--manifest", type=Path, required=True)
    step3_parser.add_argument("--output-root", type=Path, required=True)
    step3_parser.add_argument("--start", type=int, default=0)
    step3_parser.add_argument("--end", type=int)
    step3_parser.add_argument("--device-preference", default="auto")
    step3_parser.add_argument("--force-step3", action="store_true")
    step3_parser.set_defaults(func=run_step3_chunk)

    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--manifest", type=Path, required=True)
    aggregate_parser.add_argument("--output-root", type=Path, required=True)
    aggregate_parser.set_defaults(func=aggregate)

    aggregate_step3_parser = subparsers.add_parser("aggregate-step3")
    aggregate_step3_parser.add_argument("--manifest", type=Path, required=True)
    aggregate_step3_parser.add_argument("--output-root", type=Path, required=True)
    aggregate_step3_parser.set_defaults(func=aggregate_step3)

    export_step3_parser = subparsers.add_parser("export-step3-jsonl")
    export_step3_parser.add_argument("--source-jsonl", type=Path, required=True)
    export_step3_parser.add_argument("--output-jsonl", type=Path, required=True)
    export_step3_parser.add_argument("--output-root", type=Path, required=True)
    export_step3_parser.set_defaults(func=export_step3_jsonl)

    export_qwen_parser = subparsers.add_parser("export-qwen-sft")
    export_qwen_parser.add_argument("--input-jsonl", type=Path, required=True)
    export_qwen_parser.add_argument("--original-output", type=Path, required=True)
    export_qwen_parser.add_argument("--qwen-output", type=Path, required=True)
    export_qwen_parser.add_argument("--report-output", type=Path, required=True)
    export_qwen_parser.add_argument("--preview-output", type=Path, required=True)
    export_qwen_parser.add_argument("--limit", type=int)
    export_qwen_parser.add_argument("--max-boxes-per-phrase", type=int, default=5)
    export_qwen_parser.set_defaults(func=export_qwen_sft)

    export_two_stage_parser = subparsers.add_parser("export-qwen-two-stage-sft")
    export_two_stage_parser.add_argument("--input-jsonl", type=Path, required=True)
    export_two_stage_parser.add_argument("--stage1-output", type=Path, required=True)
    export_two_stage_parser.add_argument("--stage2-output", type=Path, required=True)
    export_two_stage_parser.add_argument("--report-output", type=Path, required=True)
    export_two_stage_parser.add_argument("--preview-output", type=Path, required=True)
    export_two_stage_parser.add_argument("--limit", type=int)
    export_two_stage_parser.add_argument("--max-boxes-per-phrase", type=int, default=5)
    export_two_stage_parser.set_defaults(func=export_qwen_two_stage_sft)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

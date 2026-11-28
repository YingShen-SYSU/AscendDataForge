from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping

from videoespresso_eval_common import (
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_file,
    write_json,
    write_jsonl,
)


SCHEMA_VERSION = "videoespresso_official_answer_eval_v1"
PROVENANCE_SCHEMA_VERSION = "videoespresso_official_manifest_provenance_v1"
FREEZE_SCHEMA_VERSION = "videoespresso_official_manifest_freeze_v1"
MEDIA_OVERRIDES_SCHEMA_VERSION = "videoespresso_official_media_overrides_v1"
DATASET_NAME = "VideoEspresso bench_hard"
TARGET_NAMES = ("official_eval.jsonl", "provenance.json", "freeze_summary.json")

OFFICIAL_TASK_TO_SLUG = {
    "Behavior Analysis": "behavior_analysis",
    "Causal Analysis": "causal_analysis",
    "Contextual Analysis": "contextual_analysis",
    "Cooking Process": "cooking_process",
    "Emotion Analysis": "emotion_analysis",
    "Event Dynamic Analysis": "event_dynamic_analysis",
    "Influence Analysis": "influence_analysis",
    "Interaction Analysis": "interaction_analysis",
    "Narrative Analysis": "narrative_analysis",
    "Preparation Steps / Ingredient Analysis": "preparation_steps_ingredient_analysis",
    "Role Analysis": "role_analysis",
    "Situation Analysis": "situation_analysis",
    "Theme Analysis": "theme_analysis",
    "Traffic Analysis": "traffic_analysis",
}

MediaProbe = Callable[[Path], Mapping[str, Any]]


def _load_media_overrides(
    path: Path | None,
    *,
    row_count: int,
) -> tuple[Path | None, dict[int, dict[str, Any]]]:
    if path is None:
        return None, {}
    resolved = path.resolve()
    payload = read_json(resolved)
    if not isinstance(payload, dict) or payload.get("schema_version") != MEDIA_OVERRIDES_SCHEMA_VERSION:
        raise ValueError(
            f"media override schema_version must be {MEDIA_OVERRIDES_SCHEMA_VERSION!r}"
        )
    raw_overrides = payload.get("overrides")
    if not isinstance(raw_overrides, list):
        raise ValueError("media overrides must contain an overrides array")
    by_index: dict[int, dict[str, Any]] = {}
    override_ids: set[str] = set()
    for raw in raw_overrides:
        if not isinstance(raw, dict):
            raise ValueError("every media override must be a JSON object")
        bench_index = raw.get("bench_index")
        if not isinstance(bench_index, int) or isinstance(bench_index, bool):
            raise ValueError("media override bench_index must be an integer")
        if bench_index < 0 or bench_index >= row_count:
            raise ValueError(f"media override bench_index {bench_index} is outside bench range")
        if bench_index in by_index:
            raise ValueError(f"duplicate media override bench_index: {bench_index}")
        override_id = raw.get("override_id")
        if not isinstance(override_id, str) or not override_id.strip():
            raise ValueError(f"media override {bench_index} requires a non-empty override_id")
        if override_id in override_ids:
            raise ValueError(f"duplicate media override ID: {override_id}")
        for field in (
            "source_row_sha256",
            "expected_video_path",
            "effective_video_path",
            "effective_video_sha256",
            "media_origin",
        ):
            if not isinstance(raw.get(field), str) or not raw[field].strip():
                raise ValueError(f"media override {bench_index} requires non-empty {field}")
        if not re.fullmatch(r"[0-9a-f]{64}", raw["source_row_sha256"]):
            raise ValueError(f"media override {bench_index} has invalid source_row_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", raw["effective_video_sha256"]):
            raise ValueError(f"media override {bench_index} has invalid effective_video_sha256")
        if not isinstance(raw.get("reconstruction"), dict):
            raise ValueError(f"media override {bench_index} requires reconstruction metadata")
        normalized = dict(raw)
        effective_path = Path(raw["effective_video_path"]).expanduser()
        if not effective_path.is_absolute():
            effective_path = resolved.parent / effective_path
        normalized["effective_video_path"] = str(effective_path.resolve())
        by_index[bench_index] = normalized
        override_ids.add(override_id)
    return resolved, by_index


def parse_labeled_option(value: Any) -> tuple[str, str]:
    match = re.fullmatch(r"\s*\(([A-D])\)\s*:\s*(.*?)\s*", str(value or ""), flags=re.DOTALL)
    if not match:
        raise ValueError(f"invalid option label/schema: {value!r}")
    label, text = match.groups()
    text = text.strip()
    if not text:
        raise ValueError(f"option text is empty for label {label}")
    return label, text


def parse_correct_label(value: Any) -> str:
    match = re.fullmatch(r"\s*\(([A-D])\)\s*", str(value or ""))
    if not match:
        raise ValueError(f"correct_answer must be one of (A), (B), (C), or (D): {value!r}")
    return match.group(1)


def source_row_sha256(row: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(row))


def _source_from_video_path(relative_path: str) -> str:
    parts = Path(relative_path).parts
    if len(parts) >= 3 and parts[0] == "all_video":
        return parts[1]
    return parts[0] if parts else "unknown"


def _validated_options(row: Mapping[str, Any], bench_index: int) -> tuple[list[dict[str, Any]], str]:
    raw_options = row.get("options")
    if not isinstance(raw_options, list) or len(raw_options) != 4:
        raise ValueError(f"bench index {bench_index} must contain exactly four options")
    options = []
    for source_index, raw_option in enumerate(raw_options):
        label, text = parse_labeled_option(raw_option)
        options.append({"label": label, "source_index": source_index, "text": text})
    labels = [option["label"] for option in options]
    if len(set(labels)) != 4 or set(labels) != set("ABCD"):
        raise ValueError(f"bench index {bench_index} option labels must be exactly A, B, C, D")
    correct_label = parse_correct_label(row.get("correct_answer"))
    return options, correct_label


def _validate_source_row(row: Mapping[str, Any], bench_index: int) -> None:
    for field in ("question", "answer", "task", "video_path"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"bench index {bench_index} requires non-empty {field}")
    if row["task"] not in OFFICIAL_TASK_TO_SLUG:
        raise ValueError(f"bench index {bench_index} has unknown official task: {row['task']!r}")


def _default_media_probe(path: Path, *, mode: str, timeout: int) -> Mapping[str, Any]:
    from build_videoespresso_eval_manifest import inspect_video

    return inspect_video(str(path), mode, timeout)


def _probe_media_paths(
    paths: set[Path],
    *,
    probe: MediaProbe,
    workers: int,
) -> dict[Path, dict[str, Any]]:
    if workers < 1:
        raise ValueError("media_workers must be at least 1")
    results: dict[Path, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(probe, path): path for path in paths}
        for future in as_completed(futures):
            path = futures[future]
            try:
                result = dict(future.result())
                result["sha256"] = sha256_file(path) if path.is_file() else None
                results[path] = result
            except Exception as exc:  # noqa: BLE001 - convert probe failure into audited media error
                results[path] = {
                    "path": str(path),
                    "exists": path.is_file(),
                    "probe_ok": False,
                    "decode_ok": False,
                    "errors": [f"media_audit_exception:{type(exc).__name__}:{exc}"],
                }
    return results


def _preflight_output(output_dir: Path) -> dict[str, Path]:
    targets = {name: output_dir / name for name in TARGET_NAMES}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing artifacts: {existing}")
    return targets


def materialize_official_manifest(
    *,
    bench_path: Path,
    video_root: Path,
    output_dir: Path,
    expected_rows: int = 1382,
    media_probe: MediaProbe | None = None,
    media_check: str = "probe",
    media_timeout: int = 180,
    media_workers: int = 1,
    media_overrides_path: Path | None = None,
) -> dict[str, Any]:
    bench_path = bench_path.resolve()
    video_root = video_root.resolve()
    output_dir = output_dir.resolve()
    targets = _preflight_output(output_dir)
    payload = read_json(bench_path)
    if not isinstance(payload, list):
        raise ValueError("bench_hard source must be a JSON array")
    if len(payload) != expected_rows:
        raise ValueError(f"bench_hard rows {len(payload)} != expected {expected_rows}")
    if any(not isinstance(row, dict) for row in payload):
        raise ValueError("every bench_hard row must be a JSON object")
    resolved_overrides_path, media_overrides = _load_media_overrides(
        media_overrides_path,
        row_count=len(payload),
    )

    probe = media_probe or (
        lambda path: _default_media_probe(path, mode=media_check, timeout=media_timeout)
    )
    source_sha = sha256_file(bench_path)
    original_video_paths = {
        (video_root / str(row["video_path"])).resolve()
        for row in payload
    }
    effective_video_paths = {
        Path(override["effective_video_path"])
        for override in media_overrides.values()
    }
    audited_media = _probe_media_paths(
        original_video_paths | effective_video_paths,
        probe=probe,
        workers=media_workers,
    )
    media_cache: dict[Path, dict[str, Any]] = {}
    original_media_cache: dict[Path, dict[str, Any]] = {}
    used_override_indices: set[int] = set()
    manifest_rows: list[dict[str, Any]] = []
    for bench_index, source_row in enumerate(payload):
        _validate_source_row(source_row, bench_index)
        options, correct_label = _validated_options(source_row, bench_index)
        reference = next(option for option in options if option["label"] == correct_label)
        distractors = [dict(option) for option in options if option["label"] != correct_label]
        relative_video_path = str(source_row["video_path"])
        original_video_path = (video_root / relative_video_path).resolve()
        row_sha = source_row_sha256(source_row)
        override = media_overrides.get(bench_index)
        if override is None:
            video_path = original_video_path
            media_origin = "official_test_video"
            video_sha = None
            original_media = None
            reconstruction = None
            override_id = None
        else:
            if override["source_row_sha256"] != row_sha:
                raise ValueError(f"media override {bench_index} source row SHA-256 mismatch")
            if override["expected_video_path"] != relative_video_path:
                raise ValueError(f"media override {bench_index} expected video path mismatch")
            video_path = Path(override["effective_video_path"])
            if not video_path.is_file():
                raise FileNotFoundError(f"media override {bench_index} is missing: {video_path}")
            video_sha = sha256_file(video_path)
            if video_sha != override["effective_video_sha256"]:
                raise ValueError(f"media override {bench_index} effective video SHA-256 mismatch")
            if original_video_path not in original_media_cache:
                original_media_cache[original_video_path] = audited_media[original_video_path]
            original_media = {
                "path": str(original_video_path),
                "sha256": sha256_file(original_video_path) if original_video_path.is_file() else None,
                "media_audit": original_media_cache[original_video_path],
            }
            media_origin = override["media_origin"]
            reconstruction = override["reconstruction"]
            override_id = override["override_id"]
            used_override_indices.add(bench_index)
        if video_path not in media_cache:
            media_cache[video_path] = audited_media[video_path]
        audit = media_cache[video_path]
        errors = list(audit.get("errors") or [])
        if errors:
            raise RuntimeError(f"media audit failed for {relative_video_path}: {errors}")
        task = str(source_row["task"])
        video = {
            "path": str(video_path),
            "relative_path": relative_video_path,
            "media_origin": media_origin,
            "sha256": media_cache[video_path]["sha256"],
            "media_audit": media_cache[video_path],
        }
        if override is not None:
            video.update(
                {
                    "sha256": video_sha,
                    "media_override_id": override_id,
                    "original_media": original_media,
                    "reconstruction": reconstruction,
                }
            )
        manifest_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "id": f"videoespresso_bench_hard:{bench_index:06d}:{row_sha}",
                "bench_index": bench_index,
                "sample_id": f"videoespresso_bench_hard_{bench_index:06d}",
                "qa_id": "qa_000001",
                "source": _source_from_video_path(relative_video_path),
                "task": task,
                "task_slug": OFFICIAL_TASK_TO_SLUG[task],
                "question": str(source_row["question"]),
                "answer": str(source_row["answer"]),
                "reference_answer": reference["text"],
                "correct_label": correct_label,
                "options": options,
                "distractors": distractors,
                "official": {
                    "core_frames_paths": source_row.get("core_frames_paths") or [],
                    "core_frames_captions": source_row.get("core_frames_captions") or [],
                    "evidence": source_row.get("evidence"),
                    "key_item": source_row.get("key_item") or [],
                    "raw_correct_answer": source_row.get("correct_answer"),
                    "raw_options": source_row.get("options"),
                },
                "video": video,
                "quality": {"issues": []},
                "integrity": {"errors": [], "warnings": []},
                "provenance": {
                    "dataset": DATASET_NAME,
                    "source_path": str(bench_path),
                    "source_sha256": source_sha,
                    "source_index": bench_index,
                    "source_row_sha256": row_sha,
                },
            }
        )

    unused_overrides = sorted(set(media_overrides) - used_override_indices)
    if unused_overrides:
        raise ValueError(f"media overrides were not used exactly once: {unused_overrides}")

    ids = [row["id"] for row in manifest_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("official manifest contains duplicate IDs")
    observed_tasks = Counter(row["task"] for row in manifest_rows)
    unknown_tasks = sorted(set(observed_tasks) - set(OFFICIAL_TASK_TO_SLUG))
    if unknown_tasks:
        raise ValueError(f"official manifest contains unknown tasks: {unknown_tasks}")
    media_inventory: dict[str, str] = {}
    for row in manifest_rows:
        relative_path = str(row["video"]["relative_path"])
        media_sha = str(row["video"]["sha256"])
        previous = media_inventory.setdefault(relative_path, media_sha)
        if previous != media_sha:
            raise ValueError(f"conflicting effective media for {relative_path}")
    media_inventory_sha = sha256_bytes(canonical_json_bytes(media_inventory))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(targets["official_eval.jsonl"], manifest_rows)
    provenance = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "dataset": DATASET_NAME,
        "source": {
            "path": str(bench_path),
            "sha256": source_sha,
            "rows": len(payload),
        },
        "builder": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "video_root": str(video_root),
        "media_check": media_check if media_probe is None else "injected_probe",
        "reference_contract": "correct_option_text_without_label",
        "distractor_contract": "three_non_correct_option_texts_without_labels",
        "id_contract": "videoespresso_bench_hard:<six_digit_index>:<canonical_source_row_sha256>",
        "task_mapping": OFFICIAL_TASK_TO_SLUG,
        "task_counts": dict(sorted(observed_tasks.items())),
        "media_inventory": {
            "unique_files": len(media_inventory),
            "sha256": media_inventory_sha,
            "contract": "canonical JSON mapping official relative video path to effective file SHA-256",
        },
    }
    if resolved_overrides_path is not None:
        provenance["media_overrides"] = {
            "path": str(resolved_overrides_path),
            "sha256": sha256_file(resolved_overrides_path),
            "count": len(media_overrides),
            "bench_indices": sorted(media_overrides),
            "contract": "exact bench_index + source_row_sha256 + expected_video_path binding",
        }
    write_json(targets["provenance.json"], provenance)
    counts = {
        "official_eval": len(manifest_rows),
        "tasks": len(observed_tasks),
        "unique_ids": len(set(ids)),
        "unique_videos": len(media_cache),
    }
    if resolved_overrides_path is not None:
        counts.update(
            {
                "media_overrides": len(media_overrides),
                "original_media_rows": len(manifest_rows) - len(media_overrides),
                "reconstructed_media_rows": len(media_overrides),
            }
        )
    summary = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "quality_gate_pass": True,
        "errors": [],
        "counts": counts,
        "source": {
            "path": str(bench_path),
            "sha256": source_sha,
        },
        "media_inventory_sha256": media_inventory_sha,
        "artifacts": {
            "official_eval": {
                "path": str(targets["official_eval.jsonl"]),
                "sha256": sha256_file(targets["official_eval.jsonl"]),
            },
            "provenance": {
                "path": str(targets["provenance.json"]),
                "sha256": sha256_file(targets["provenance.json"]),
            },
        },
    }
    write_json(targets["freeze_summary.json"], summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-hard", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=1382)
    parser.add_argument("--media-check", choices=("none", "probe", "full"), default="probe")
    parser.add_argument("--media-timeout", type=int, default=180)
    parser.add_argument("--media-workers", type=int, default=4)
    parser.add_argument("--media-overrides", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = materialize_official_manifest(
        bench_path=args.bench_hard,
        video_root=args.video_root,
        output_dir=args.output_dir,
        expected_rows=args.expected_rows,
        media_check=args.media_check,
        media_timeout=args.media_timeout,
        media_workers=args.media_workers,
        media_overrides_path=args.media_overrides,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

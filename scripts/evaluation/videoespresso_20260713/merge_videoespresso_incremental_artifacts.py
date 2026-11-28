#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def read_jsonl_collection(path: Path, *, filename: str) -> list[dict[str, Any]]:
    if path.is_file():
        return read_jsonl(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(path.rglob(filename))
    if not files:
        raise FileNotFoundError(f"No {filename} files under {path}")
    return [row for file_path in files for row in read_jsonl(file_path)]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_map(rows: Sequence[Mapping[str, Any]], *, label: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        row_id = str(row.get("id") or "")
        if not row_id or row_id in result:
            raise ValueError(f"{label} contains missing or duplicate IDs")
        result[row_id] = row
    return result


def _merge_base(
    manifest: Sequence[Mapping[str, Any]],
    old_rows: Sequence[Mapping[str, Any]],
    changed_rows: Sequence[Mapping[str, Any]],
) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
    manifest_map = _unique_map(manifest, label="manifest")
    old_map = _unique_map(old_rows, label="old artifacts")
    changed_map = _unique_map(changed_rows, label="changed artifacts")
    manifest_ids = [str(row["id"]) for row in manifest]
    expected_changed_ids = {
        str(row["id"]) for row in manifest if row.get("redesign_provenance")
    }
    if set(old_map) != set(manifest_map):
        raise ValueError("Old artifact IDs must exactly match the full manifest")
    if set(changed_map) != expected_changed_ids:
        raise ValueError(
            "Replacement IDs must exactly match redesigned manifest IDs: "
            f"expected={len(expected_changed_ids)}, actual={len(changed_map)}"
        )
    return [
        (
            manifest_map[row_id],
            copy.deepcopy(dict(changed_map[row_id] if row_id in changed_map else old_map[row_id])),
        )
        for row_id in manifest_ids
    ]


def merge_predictions(
    manifest: Sequence[Mapping[str, Any]],
    old_rows: Sequence[Mapping[str, Any]],
    changed_rows: Sequence[Mapping[str, Any]],
    *,
    manifest_sha: str,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for index, (manifest_row, artifact) in enumerate(
        _merge_base(manifest, old_rows, changed_rows)
    ):
        if artifact.get("status") != "ok":
            raise ValueError(f"Prediction is not successful for {manifest_row['id']}")
        artifact.update(
            {
                "row_index": index,
                "manifest_sha256": manifest_sha,
                "question": manifest_row.get("question"),
                "reference_answer": manifest_row.get("answer"),
                "original_answer": manifest_row.get("answer"),
                "qa_id": manifest_row.get("qa_id"),
                "sample_id": manifest_row.get("sample_id"),
                "task": manifest_row.get("task"),
                "reasoning_axis": manifest_row.get("reasoning_axis"),
                "source": manifest_row.get("source"),
            }
        )
        merged.append(artifact)
    return merged


def merge_candidates(
    manifest: Sequence[Mapping[str, Any]],
    old_rows: Sequence[Mapping[str, Any]],
    changed_rows: Sequence[Mapping[str, Any]],
    *,
    manifest_sha: str,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for manifest_row, artifact in _merge_base(manifest, old_rows, changed_rows):
        if artifact.get("reference_answer") != manifest_row.get("answer"):
            raise ValueError(f"Candidate reference mismatch for {manifest_row['id']}")
        distractors = artifact.get("distractors")
        if not isinstance(distractors, list) or len(distractors) != 3:
            raise ValueError(f"Expected three distractors for {manifest_row['id']}")
        artifact.update(
            {
                "manifest_sha256": manifest_sha,
                "question": manifest_row.get("question"),
                "qa_id": manifest_row.get("qa_id"),
                "sample_id": manifest_row.get("sample_id"),
                "task": manifest_row.get("task"),
                "reasoning_axis": manifest_row.get("reasoning_axis"),
                "source": manifest_row.get("source"),
            }
        )
        merged.append(artifact)
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--old-predictions", type=Path, required=True)
    parser.add_argument("--changed-predictions", type=Path, required=True)
    parser.add_argument("--old-candidates", type=Path, required=True)
    parser.add_argument("--changed-candidates", type=Path, required=True)
    parser.add_argument("--output-predictions", type=Path, required=True)
    parser.add_argument("--prediction-summary", type=Path, required=True)
    parser.add_argument("--output-candidates", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=500)
    parser.add_argument("--expected-changed", type=int, default=139)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = read_jsonl(args.manifest)
    old_predictions = read_jsonl(args.old_predictions)
    changed_predictions = read_jsonl(args.changed_predictions)
    old_candidates = read_jsonl(args.old_candidates)
    changed_candidates = read_jsonl_collection(
        args.changed_candidates, filename="candidates.jsonl"
    )
    if len(manifest) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} manifest rows")
    changed_count = sum(bool(row.get("redesign_provenance")) for row in manifest)
    if changed_count != args.expected_changed:
        raise ValueError(f"Expected {args.expected_changed} redesigned rows, got {changed_count}")
    manifest_sha = sha256_file(args.manifest)
    predictions = merge_predictions(
        manifest,
        old_predictions,
        changed_predictions,
        manifest_sha=manifest_sha,
    )
    candidates = merge_candidates(
        manifest,
        old_candidates,
        changed_candidates,
        manifest_sha=manifest_sha,
    )
    write_jsonl(args.output_predictions, predictions)
    write_jsonl(args.output_candidates, candidates)
    prediction_sha = sha256_file(args.output_predictions)
    candidate_sha = sha256_file(args.output_candidates)
    write_json(
        args.prediction_summary,
        {
            "schema_version": "videoespresso_qwen_eval_summary_v1",
            "success": True,
            "manifest_sha256": manifest_sha,
            "output": str(args.output_predictions.resolve()),
            "output_sha256": prediction_sha,
            "total_output_rows": len(predictions),
            "selected_rows": len(predictions),
            "missing_output_ids": [],
            "unexpected_output_ids": [],
            "unresolved_error_ids": [],
            "duplicate_output_ids": False,
            "errors_this_run": 0,
            "incremental_reused_rows": len(predictions) - len(changed_predictions),
            "incremental_recomputed_rows": len(changed_predictions),
        },
    )
    write_json(
        args.candidate_summary,
        {
            "schema_version": "videoespresso_ds_distractor_merged_summary_v1",
            "protocol_version": "videoespresso_ds_semantic_v1",
            "success": True,
            "manifest_sha256": manifest_sha,
            "output": str(args.output_candidates.resolve()),
            "output_sha256": candidate_sha,
            "output_rows": len(candidates),
            "unique_ids": len(candidates),
            "distractor_count": sum(len(row["distractors"]) for row in candidates),
            "failure_count": 0,
            "ordered_by_manifest": True,
            "incremental_reused_rows": len(candidates) - len(changed_candidates),
            "incremental_recomputed_rows": len(changed_candidates),
            "errors": [],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

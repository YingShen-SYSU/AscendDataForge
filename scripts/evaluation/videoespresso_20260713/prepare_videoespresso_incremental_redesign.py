#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


QA_FIELDS = (
    "question",
    "answer",
    "reasoning_steps",
    "source_core_frame_ids",
    "redesign_provenance",
)
CHANGE_FIELDS = ("question", "answer", "reasoning_steps", "source_core_frame_ids")


@dataclass(frozen=True)
class PreparedManifests:
    full_rows: list[dict[str, Any]]
    changed_rows: list[dict[str, Any]]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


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


def prepare_manifests(
    old_rows: Sequence[Mapping[str, Any]],
    redesigned_rows: Sequence[Mapping[str, Any]],
    *,
    expected_changed: int,
) -> PreparedManifests:
    old_ids = [str(row.get("id")) for row in old_rows]
    redesigned_ids = [str(row.get("id")) for row in redesigned_rows]
    if old_ids != redesigned_ids or len(set(old_ids)) != len(old_ids):
        raise ValueError("Old and redesigned ordered IDs must match exactly and be unique")

    full_rows: list[dict[str, Any]] = []
    changed_rows: list[dict[str, Any]] = []
    for old, redesigned in zip(old_rows, redesigned_rows):
        old_video = old.get("video") or {}
        redesigned_video = redesigned.get("video") or {}
        old_video_path = old_video.get("path") or old_video.get("local_video_path")
        redesigned_video_path = (
            redesigned_video.get("path") or redesigned_video.get("local_video_path")
        )
        if old_video_path != redesigned_video_path:
            raise ValueError(f"Video identity changed for {old.get('id')}")
        changed = any(old.get(field) != redesigned.get(field) for field in CHANGE_FIELDS)
        merged = copy.deepcopy(dict(old))
        for field in QA_FIELDS:
            if field in redesigned:
                merged[field] = copy.deepcopy(redesigned[field])
            elif field == "redesign_provenance":
                merged.pop(field, None)
        full_rows.append(merged)
        if changed:
            changed_rows.append(copy.deepcopy(merged))

    if len(changed_rows) != expected_changed:
        raise ValueError(
            f"Expected {expected_changed} changed rows, got {len(changed_rows)}"
        )
    return PreparedManifests(full_rows=full_rows, changed_rows=changed_rows)


def freeze_summary(
    *,
    manifest: Path,
    source: Path,
    rows: int,
    videos: int,
    scope: str,
) -> dict[str, Any]:
    return {
        "schema_version": "videoespresso_incremental_redesign_freeze_v1",
        "quality_gate_pass": True,
        "scope": scope,
        "counts": {"answer_eval": rows, "videos": videos},
        "artifacts": {
            "answer_eval": {
                "path": str(manifest.resolve()),
                "sha256": sha256_file(manifest),
            }
        },
        "source": {
            "path": str(source.resolve()),
            "sha256": sha256_file(source),
        },
        "errors": [],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-manifest", type=Path, required=True)
    parser.add_argument("--redesigned", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=500)
    parser.add_argument("--expected-changed", type=int, default=139)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    old_rows = read_jsonl(args.old_manifest)
    redesigned_rows = read_jsonl(args.redesigned)
    if len(old_rows) != args.expected_rows or len(redesigned_rows) != args.expected_rows:
        raise ValueError("Full manifest row contract failed")
    prepared = prepare_manifests(
        old_rows,
        redesigned_rows,
        expected_changed=args.expected_changed,
    )

    full_dir = args.output_root / "manifest"
    changed_dir = args.output_root / "changed_manifest"
    full_path = full_dir / "answer_eval.jsonl"
    changed_path = changed_dir / "answer_eval.jsonl"
    write_jsonl(full_path, prepared.full_rows)
    write_jsonl(changed_path, prepared.changed_rows)
    write_json(
        full_dir / "freeze_summary.json",
        freeze_summary(
            manifest=full_path,
            source=args.redesigned,
            rows=len(prepared.full_rows),
            videos=len({str(row.get("sample_id")) for row in prepared.full_rows}),
            scope="full_500",
        ),
    )
    write_json(
        changed_dir / "freeze_summary.json",
        freeze_summary(
            manifest=changed_path,
            source=args.redesigned,
            rows=len(prepared.changed_rows),
            videos=len({str(row.get("sample_id")) for row in prepared.changed_rows}),
            scope="changed_139",
        ),
    )
    write_json(
        args.output_root / "prepare_summary.json",
        {
            "schema_version": "videoespresso_incremental_redesign_prepare_v1",
            "success": True,
            "full_rows": len(prepared.full_rows),
            "changed_rows": len(prepared.changed_rows),
            "full_manifest_sha256": sha256_file(full_path),
            "changed_manifest_sha256": sha256_file(changed_path),
            "errors": [],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare, validate, and audit Codex-generated VideoEspresso QA batches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from videoespresso_difficulty_alignment import (
    build_compact_step1_packet,
    build_evidence_packets,
    build_official_evidence_packets,
    build_official_profile,
    evaluate_acceptance,
    split_packets_by_video,
    validate_generated_batch,
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row must be an object at {path}:{line_number}")
        rows.append(value)
    return rows


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    _atomic_write(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_video_path(video: dict[str, Any]) -> str:
    return str(video.get("relative_path") or video.get("video_path") or "").strip()


def _media_index(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    index: dict[str, dict[str, Any]] = {}
    if path.suffix.lower() == ".json":
        loaded = read_json(path)
        rows = loaded if isinstance(loaded, list) else [loaded]
    else:
        rows = read_jsonl(path)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"media manifest row must be an object: {path}")
        video = dict(row.get("video") or {})
        if not video:
            video = {
                "path": row.get("local_video_path"),
                "relative_path": row.get("video_path"),
                "media_origin": "synthetic_source_video",
                "media_audit": {
                    key: row.get(key)
                    for key in ("duration_sec", "avg_frame_rate", "nb_frames", "width", "height")
                    if row.get(key) is not None
                },
            }
        relative = _relative_video_path(video)
        if relative and relative not in index:
            index[relative] = video
    return index


def build_eval_manifest(
    accepted: Sequence[dict[str, Any]],
    packets_by_id: dict[str, dict[str, Any]],
    media_by_relative_path: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in accepted:
        packet = packets_by_id[str(row["packet_id"])]
        packet_video = dict(packet.get("video") or {})
        relative = _relative_video_path(packet_video)
        frozen_video = dict(media_by_relative_path.get(relative) or {})
        path = str(
            frozen_video.get("path")
            or packet_video.get("local_video_path")
            or packet_video.get("path")
            or ""
        )
        video = {
            "path": path,
            "relative_path": relative,
            "media_origin": frozen_video.get("media_origin") or "synthetic_source_video",
        }
        for key in ("sha256", "media_audit"):
            value = frozen_video.get(key) or packet_video.get(key)
            if value is not None:
                video[key] = value
        rows.append(
            {
                "schema_version": "videoespresso_codex_answer_eval_v1",
                "id": row["id"],
                "sample_id": row["packet_id"],
                "qa_id": row["id"],
                "source": packet_video.get("source"),
                "task": row["task"],
                "question": row["question"],
                "answer": row["answer"],
                "reference_answer": row["answer"],
                "reasoning_steps": row["reasoning_steps"],
                "evidence_ids": row["evidence_ids"],
                "difficulty_level": row["difficulty_level"],
                "inference_relation": row["inference_relation"],
                "generator": row["generator"],
                "distractors": row.get("distractors") or [],
                "quality": {"issues": []},
                "video": video,
            }
        )
    return rows


def command_profile_official(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.judgments)
    profile = build_official_profile(rows)
    write_json(args.output, profile)
    print(json.dumps({"rows": profile["row_count"], "tasks": len(profile["tasks"]), "output": str(args.output)}))
    return 0


def command_export_packets(args: argparse.Namespace) -> int:
    source_rows = read_jsonl(args.source)
    packets = build_evidence_packets(source_rows)
    splits = split_packets_by_video(packets, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "packets.jsonl", packets)
    write_json(args.output_dir / "splits.json", {"seed": args.seed, "splits": splits})
    summary = {
        "source_rows": len(source_rows),
        "packet_count": len(packets),
        "split_counts": {name: len(ids) for name, ids in splits.items()},
    }
    write_json(args.output_dir / "packet_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def command_export_step1_dir(args: argparse.Namespace) -> int:
    paths = sorted(args.input_root.rglob("*_step1_caption_groups_compact.json"))
    if not paths:
        raise ValueError(f"no compact step1 files found under {args.input_root}")
    packets: list[dict[str, Any]] = []
    rejections: list[dict[str, str]] = []
    for path in paths:
        row: Any = None
        try:
            row = read_json(path)
            packets.append(build_compact_step1_packet(row))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            video_id = ""
            if isinstance(row, dict):
                video_id = str((row.get("video") or {}).get("id") or "")
            rejections.append({"source_path": str(path), "video_id": video_id, "reason": str(error)})
    packets.sort(key=lambda packet: str(packet["packet_id"]))
    if not packets:
        raise ValueError(f"all compact step1 files were rejected under {args.input_root}")
    packet_ids = [str(packet["packet_id"]) for packet in packets]
    if len(set(packet_ids)) != len(packet_ids):
        raise ValueError("compact step1 directory contains duplicate video ids")
    splits = split_packets_by_video(packets, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "packets.jsonl", packets)
    write_jsonl(args.output_dir / "source_rejections.jsonl", rejections)
    write_json(args.output_dir / "splits.json", {"seed": args.seed, "splits": splits})
    summary = {
        "source_files": len(paths),
        "packet_count": len(packets),
        "rejected_source_files": len(rejections),
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "qa_fields_exported": 0,
    }
    write_json(args.output_dir / "packet_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def command_export_official_packets(args: argparse.Namespace) -> int:
    source_rows = read_jsonl(args.manifest)
    packets = build_official_evidence_packets(source_rows)
    splits = split_packets_by_video(packets, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "official_frame_packets.jsonl", packets)
    write_json(args.output_dir / "official_frame_splits.json", {"seed": args.seed, "splits": splits})
    summary = {
        "source_rows": len(source_rows),
        "packet_count": len(packets),
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "qa_fields_exported": 0,
    }
    write_json(args.output_dir / "official_frame_packet_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


def command_import_codex_batch(args: argparse.Namespace) -> int:
    packets = read_jsonl(args.packets)
    packets_by_id = {str(packet["packet_id"]): packet for packet in packets}
    if len(packets_by_id) != len(packets):
        raise ValueError("packets contain duplicate packet_id values")
    rows = read_jsonl(args.generated)
    report = validate_generated_batch(rows, packets_by_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "accepted.jsonl", report["accepted"])
    rejected = [row for row in rows if str(row.get("id") or "") in report["issues"]]
    write_jsonl(args.output_dir / "rejected.jsonl", rejected)
    validation = {key: value for key, value in report.items() if key != "accepted"}
    write_json(args.output_dir / "validation.json", validation)
    eval_manifest = build_eval_manifest(
        report["accepted"],
        packets_by_id,
        _media_index(args.media_manifest),
    )
    eval_path = args.output_dir / "eval_manifest.jsonl"
    write_jsonl(eval_path, eval_manifest)
    write_json(
        args.output_dir / "freeze_summary.json",
        {
            "schema_version": "videoespresso_codex_eval_freeze_v1",
            "quality_gate_pass": report["rejected_count"] == 0,
            "artifacts": {
                "answer_eval": {
                    "path": str(eval_path.resolve()),
                    "rows": len(eval_manifest),
                    "sha256": sha256_file(eval_path),
                }
            },
        },
    )
    print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
    return 0 if report["rejected_count"] == 0 else 2


def command_audit(args: argparse.Namespace) -> int:
    profile = read_json(args.profile)
    audits = [read_json(path) for path in args.audit_metrics]
    report = evaluate_acceptance(
        profile,
        audits,
        tolerance=args.tolerance,
        minimum_rows=args.minimum_rows,
    )
    write_json(args.output, report)
    print(json.dumps({"accepted": report["accepted"], "failures": len(report["failures"])}))
    return 0 if report["accepted"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser("profile-official")
    profile.add_argument("--judgments", type=Path, required=True)
    profile.add_argument("--output", type=Path, required=True)
    profile.set_defaults(handler=command_profile_official)

    export = commands.add_parser("export-packets")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--seed", default="videoespresso-alignment-v1")
    export.set_defaults(handler=command_export_packets)

    step1_export = commands.add_parser("export-step1-dir")
    step1_export.add_argument("--input-root", type=Path, required=True)
    step1_export.add_argument("--output-dir", type=Path, required=True)
    step1_export.add_argument("--seed", default="videoespresso-step1-alignment-v1")
    step1_export.set_defaults(handler=command_export_step1_dir)

    official_export = commands.add_parser("export-official-packets")
    official_export.add_argument("--manifest", type=Path, required=True)
    official_export.add_argument("--output-dir", type=Path, required=True)
    official_export.add_argument("--seed", default="videoespresso-official-frame-alignment-v1")
    official_export.set_defaults(handler=command_export_official_packets)

    imported = commands.add_parser("import-codex-batch")
    imported.add_argument("--packets", type=Path, required=True)
    imported.add_argument("--generated", type=Path, required=True)
    imported.add_argument("--output-dir", type=Path, required=True)
    imported.add_argument("--media-manifest", type=Path)
    imported.set_defaults(handler=command_import_codex_batch)

    audit = commands.add_parser("audit")
    audit.add_argument("--profile", type=Path, required=True)
    audit.add_argument("--audit-metrics", type=Path, action="append", required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--tolerance", type=float, default=0.02)
    audit.add_argument("--minimum-rows", type=int, default=50)
    audit.set_defaults(handler=command_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

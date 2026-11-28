from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_jsonl, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thumb-width", type=int, default=420)
    parser.add_argument("--thumb-height", type=int, default=260)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    return parser.parse_args()


def wrapped_lines(text: Any, width: int) -> list[str]:
    return textwrap.wrap(str(text or ""), width=width, replace_whitespace=False) or [""]


def bbox_color(index: int) -> tuple[int, int, int]:
    colors = (
        (255, 70, 70),
        (70, 210, 90),
        (70, 130, 255),
        (255, 190, 50),
        (210, 80, 230),
        (50, 210, 210),
    )
    return colors[index % len(colors)]


def render_row(
    row: dict[str, Any],
    target: Path,
    thumb_width: int,
    thumb_height: int,
    columns: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    from PIL import Image, ImageDraw, ImageFont

    evidence_frames = row.get("evidence_frames") or []
    spatial = ((row.get("multimodal_cot") or {}).get("spatial_annotations") or [])
    spatial_by_core: dict[str, list[dict[str, Any]]] = {}
    for annotation in spatial:
        if isinstance(annotation, dict):
            spatial_by_core.setdefault(str(annotation.get("core_frame_id") or ""), []).append(annotation)

    header_lines = [
        f"ID: {row.get('id')}",
        f"Source / Task / Axis: {row.get('source')} / {row.get('task')} / {row.get('reasoning_axis')}",
        f"Review reason: {row.get('review_reason')}",
        f"Quality issues: {', '.join((row.get('quality') or {}).get('issues') or []) or '<none>'}",
        "Question: " + str(row.get("question") or ""),
        "Reference answer: " + str(row.get("answer") or ""),
        "Evidence summary: " + str(row.get("evidence_summary") or ""),
    ]
    wrapped: list[str] = []
    for line in header_lines:
        wrapped.extend(wrapped_lines(line, 145))
    line_height = 18
    header_height = max(150, 20 + line_height * len(wrapped))
    rows = max(1, math.ceil(max(1, len(evidence_frames)) / columns))
    width = columns * thumb_width
    height = header_height + rows * thumb_height
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    y = 10
    for line in wrapped:
        draw.text((10, y), line, fill="black", font=font)
        y += line_height

    frame_results: list[dict[str, Any]] = []
    for frame_index, frame in enumerate(evidence_frames):
        core_id = str(frame.get("core_frame_id") or "")
        frame_path = str(frame.get("frame_path") or "")
        left = (frame_index % columns) * thumb_width
        top = header_height + (frame_index // columns) * thumb_height
        cell = Image.new("RGB", (thumb_width, thumb_height), (235, 235, 235))
        cell_draw = ImageDraw.Draw(cell)
        result = {"core_frame_id": core_id, "frame_path": frame_path, "ok": False}
        try:
            with Image.open(frame_path) as opened:
                image = opened.convert("RGB")
            original_width, original_height = image.size
            annotations = spatial_by_core.get(core_id, [])
            annotated = image.copy()
            annotation_draw = ImageDraw.Draw(annotated)
            for annotation_index, annotation in enumerate(annotations):
                bbox = annotation.get("bbox_xyxy") or []
                if len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = [float(value) for value in bbox]
                x1, x2 = max(0.0, x1), min(float(original_width), x2)
                y1, y2 = max(0.0, y1), min(float(original_height), y2)
                color = bbox_color(annotation_index)
                annotation_draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
                label = str(annotation.get("phrase") or annotation.get("label") or "")
                annotation_draw.text((x1 + 2, max(0.0, y1 - 12)), label[:38], fill=color, font=font)
            available_height = thumb_height - 42
            scale = min(thumb_width / original_width, available_height / original_height)
            resized = annotated.resize(
                (max(1, round(original_width * scale)), max(1, round(original_height * scale))),
                Image.Resampling.LANCZOS,
            )
            paste_x = (thumb_width - resized.width) // 2
            paste_y = 22 + (available_height - resized.height) // 2
            cell.paste(resized, (paste_x, paste_y))
            label = f"{core_id} | t={frame.get('timestamp_sec')}s | frame={frame.get('frame_index')}"
            cell_draw.text((5, 4), label, fill="black", font=font)
            caption = str(frame.get("caption") or "")
            cell_draw.text((5, thumb_height - 17), caption[:75], fill="black", font=font)
            result.update(
                {
                    "ok": True,
                    "width": original_width,
                    "height": original_height,
                    "spatial_annotation_count": len(annotations),
                }
            )
        except Exception as exc:  # noqa: BLE001
            cell_draw.text((8, 8), f"FRAME ERROR: {type(exc).__name__}: {exc}", fill="red", font=font)
            result["error"] = f"{type(exc).__name__}:{exc}"
        canvas.paste(cell, (left, top))
        frame_results.append(result)

    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="JPEG", quality=jpeg_quality, optimize=True)
    return {
        "id": row.get("id"),
        "sample_id": row.get("sample_id"),
        "qa_id": row.get("qa_id"),
        "sheet_path": str(target),
        "sheet_sha256": sha256_file(target),
        "frames": frame_results,
    }


def main() -> int:
    args = parse_args()
    rows = list(read_jsonl(args.queue))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    failures = 0
    for row in rows:
        safe_id = str(row["id"]).replace(":", "__").replace("/", "_")
        target = args.output_dir / f"{safe_id}.jpg"
        result = render_row(
            row,
            target,
            args.thumb_width,
            args.thumb_height,
            args.columns,
            args.jpeg_quality,
        )
        failures += sum(not frame.get("ok") for frame in result["frames"])
        index.append(result)
    summary = {
        "schema_version": "videoespresso_semantic_review_sheets_v1",
        "queue": str(args.queue.resolve()),
        "queue_sha256": sha256_file(args.queue),
        "sheet_count": len(index),
        "frame_render_failures": failures,
        "sheets": index,
    }
    write_json(args.output_dir / "index.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if failures == 0 and len(index) == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())

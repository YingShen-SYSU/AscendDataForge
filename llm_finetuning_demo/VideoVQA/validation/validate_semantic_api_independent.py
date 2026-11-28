#!/usr/bin/env python3
"""Independent integrity and score validation for multimodal API judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path, PurePosixPath
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_rows(path: Path) -> list[dict[str, Any]]:
    value = read_json(path) if path.suffix.lower() == ".json" else read_jsonl(path)
    if isinstance(value, dict):
        value = value.get("data") or value.get("rows")
    if not isinstance(value, list):
        raise ValueError(f"expected row list: {path}")
    return value


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_id(row: dict[str, Any]) -> str:
    raw = json.dumps(
        [row["video_path"], row["question"], row["answer"], row.get("options", []), row.get("correct_answer")],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def option_label(value: Any) -> str:
    match = re.match(r"\s*\(?([A-D])\)?\s*[:.)-]", str(value or ""), flags=re.I)
    if not match:
        raise ValueError(f"invalid option label: {value!r}")
    return match.group(1).upper()


def option_text(value: Any) -> str:
    return re.sub(r"^\s*\(?[A-D]\)?\s*[:.)-]\s*", "", str(value or ""), flags=re.I).strip()


def correct_option_label(value: Any) -> str:
    match = re.search(r"[A-D]", str(value or "").upper())
    if not match:
        raise ValueError(f"invalid correct_answer: {value!r}")
    return match.group(0)


def expected_candidate_texts(row: dict[str, Any]) -> tuple[str, list[str]]:
    options = list(row.get("options") or row.get("official_options") or [])
    correct = correct_option_label(row.get("correct_answer"))
    return str(row["answer"]).strip(), [option_text(item) for item in options if option_label(item) != correct]


def resolve_images(row, image_root):
    values = row.get("core_frames_paths") or row.get("keyframes_path") or row.get("frame_paths") or []
    result = []
    for value in values:
        raw = Path(str(value))
        path = raw if raw.is_absolute() else image_root.joinpath(*PurePosixPath(str(value)).parts)
        result.append(str(path.resolve()))
    return result


def verdict(reference, distractors, threshold):
    maximum = max(distractors)
    threshold_pass = reference >= threshold
    distractor_pass = maximum <= reference
    return {
        "correct": threshold_pass and distractor_pass,
        "threshold": threshold,
        "threshold_pass": threshold_pass,
        "distractor_pass": distractor_pass,
        "reference_score": reference,
        "max_distractor_score": maximum,
        "reference_margin": reference - maximum,
    }


def summarize(rows):
    result = {}
    for arm in ("base", "route_a"):
        values = [row for row in rows if row["arm"] == arm]
        result[arm] = {
            "rows": len(values),
            "correct": sum(bool(row["correct"]) for row in values),
            "accuracy": statistics.mean(float(row["correct"]) for row in values),
            "mean_reference_score": statistics.mean(float(row["reference_score"]) for row in values),
        }
    paired = {}
    for row in rows:
        paired.setdefault(row["row_id"], {})[row["arm"]] = row
    deltas = [int(arms["route_a"]["correct"]) - int(arms["base"]["correct"]) for arms in paired.values()]
    result["paired"] = {
        "rows": len(paired),
        "route_a_wins": sum(value > 0 for value in deltas),
        "route_a_losses": sum(value < 0 for value in deltas),
        "ties": sum(value == 0 for value in deltas),
        "accuracy_delta": result["route_a"]["accuracy"] - result["base"]["accuracy"],
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--base-answers", type=Path, required=True)
    parser.add_argument("--route-a-answers", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"status": "dry_run_passed", "protocol": args.protocol, "judge_model": args.judge_model}, sort_keys=True))
        return 0
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = read_rows(args.manifest)
    expected_rows = len(manifest) if args.expected_rows is None else args.expected_rows
    base = read_jsonl(args.base_answers)
    route = read_jsonl(args.route_a_answers)
    judgments = read_jsonl(args.judgments)
    metadata = read_json(args.metadata)
    recorded_summary = read_json(args.summary)
    errors = []
    ids = [row_id(row) for row in manifest]
    if len(manifest) != expected_rows:
        errors.append("manifest_rows")
    for name, predictions in (("base", base), ("route_a", route)):
        if [str(row.get("id")) for row in predictions] != ids:
            errors.append(f"{name}_prediction_ids")
    if len(judgments) != expected_rows * 2:
        errors.append("judgment_rows")
    if metadata.get("protocol") != args.protocol or metadata.get("judge_model") != args.judge_model:
        errors.append("metadata_protocol")
    if metadata.get("api_key_stored") is not False or not metadata.get("multimodal"):
        errors.append("metadata_api_security")
    if metadata.get("manifest_sha256") != sha_file(args.manifest):
        errors.append("metadata_manifest_hash")
    prediction_maps = {
        "base": {str(row.get("id")): row for row in base},
        "route_a": {str(row.get("id")): row for row in route},
    }
    source_map = {row_id(row): row for row in manifest}
    seen = set()
    recomputed = []
    for judgment in judgments:
        rid = str(judgment.get("row_id"))
        arm = str(judgment.get("arm"))
        prefix = f"{rid}:{arm}"
        if (rid, arm) in seen:
            errors.append(prefix + ":duplicate")
        seen.add((rid, arm))
        source = source_map.get(rid)
        prediction = prediction_maps.get(arm, {}).get(rid)
        if source is None or prediction is None:
            errors.append(prefix + ":unknown")
            continue
        if judgment.get("protocol") != args.protocol or judgment.get("judge_model") != args.judge_model:
            errors.append(prefix + ":protocol")
        if judgment.get("question") != str(source["question"]).strip():
            errors.append(prefix + ":question")
        if judgment.get("prediction") != str(prediction.get("prediction", "")).strip():
            errors.append(prefix + ":prediction")
        if judgment.get("reference") != str(source["answer"]).strip():
            errors.append(prefix + ":reference")
        expected_images = resolve_images(source, args.image_root)
        if judgment.get("image_paths") != expected_images or len(judgment.get("image_sha256", [])) != len(expected_images):
            errors.append(prefix + ":images")
        candidates = judgment.get("candidates") or []
        scores = judgment.get("scores") or []
        if len(candidates) != 4 or len(scores) != 4:
            errors.append(prefix + ":candidate_count")
            continue
        candidate_ids = {item.get("candidate_id") for item in candidates}
        if candidate_ids != {item.get("candidate_id") for item in scores} or candidate_ids != {"C0", "C1", "C2", "C3"}:
            errors.append(prefix + ":candidate_ids")
            continue
        reference_text, distractor_texts = expected_candidate_texts(source)
        references = [item for item in candidates if item.get("kind") == "reference"]
        distractors = [item for item in candidates if item.get("kind") == "distractor"]
        if len(references) != 1 or references[0].get("text") != reference_text or sorted(item.get("text") for item in distractors) != sorted(distractor_texts):
            errors.append(prefix + ":candidate_texts")
        by_score = {item["candidate_id"]: item for item in scores}
        reference_id = references[0]["candidate_id"]
        reference_score = float(by_score[reference_id]["similarity"])
        distractor_scores = [float(item["similarity"]) for key, item in by_score.items() if key != reference_id]
        calculated = verdict(reference_score, distractor_scores, float(judgment.get("threshold", 80.0)))
        for key, value in calculated.items():
            if judgment.get(key) != value:
                errors.append(prefix + f":score:{key}")
        recomputed.append({**judgment, **calculated})
    if len(seen) != expected_rows * 2:
        errors.append("judgment_coverage")
    calculated_summary = summarize(recomputed) if recomputed else None
    if recorded_summary.get("protocol") != args.protocol or recorded_summary.get("judge_model") != args.judge_model:
        errors.append("summary_protocol")
    if recorded_summary.get("judgments_sha256") != sha_file(args.judgments):
        errors.append("summary_judgments_hash")
    if recorded_summary.get("results") != calculated_summary:
        errors.append("summary_results")
    report = {
        "status": "passed" if not errors else "failed",
        "protocol": args.protocol,
        "judge_model": args.judge_model,
        "rows": expected_rows,
        "judgments": len(judgments),
        "multimodal": True,
        "errors": errors[:200],
        "recomputed_results": calculated_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())

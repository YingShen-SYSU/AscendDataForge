#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


def load(path: Path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_id(row):
    raw = json.dumps(
        [
            row["video_path"],
            row["question"],
            row["answer"],
            row.get("options", []),
            row.get("correct_answer"),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--mode", choices=("evidence", "answer"), required=True)
    parser.add_argument("--answer-context", choices=("direct", "evidence_assisted"))
    parser.add_argument("--route", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = load(Path(args.annotations))
    predictions = load(Path(args.predictions))
    expected = [row_id(row) for row in rows]
    observed = [row.get("id") for row in predictions]
    errors = []
    if len(predictions) != len(rows):
        errors.append(f"count mismatch: {len(predictions)} != {len(rows)}")
    if len(set(observed)) != len(observed):
        errors.append("duplicate prediction IDs")
    if observed != expected:
        errors.append("prediction IDs/order do not match annotations")
    for index, item in enumerate(predictions):
        if item.get("mode") != args.mode:
            errors.append(f"row {index}: mode mismatch")
        if item.get("route") != args.route:
            errors.append(f"row {index}: route mismatch")
        if args.answer_context and item.get("answer_context") != args.answer_context:
            errors.append(f"row {index}: answer_context mismatch")
        if not str(item.get("prediction", "")).strip():
            errors.append(f"row {index}: empty prediction")
    result = {
        "status": "passed" if not errors else "failed",
        "annotations": str(args.annotations),
        "predictions": str(args.predictions),
        "expected_rows": len(rows),
        "prediction_rows": len(predictions),
        "mode": args.mode,
        "answer_context": args.answer_context,
        "route": args.route,
        "errors": errors[:100],
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

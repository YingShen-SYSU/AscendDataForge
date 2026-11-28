#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


def read_rows(path):
    path = Path(path)
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else value.get("data", [])
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_id(row):
    raw = json.dumps(
        [row["video_path"], row["question"], row["answer"], row.get("options", []), row.get("correct_answer")],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"status": "dry_run_passed", "route": args.route}, sort_keys=True))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    annotations = read_rows(args.annotations)
    predictions = read_rows(args.predictions)
    expected_ids = [row_id(row) for row in annotations]
    observed_ids = [str(row.get("id", "")) for row in predictions]
    errors = []
    if observed_ids != expected_ids:
        errors.append("prediction IDs/order do not match annotations")
    if len(observed_ids) != len(set(observed_ids)):
        errors.append("duplicate prediction IDs")
    for index, (source, prediction) in enumerate(zip(annotations, predictions)):
        if not str(prediction.get("prediction", "")).strip():
            errors.append(f"row {index}: empty prediction")
        if prediction.get("question") not in (None, source.get("question")):
            errors.append(f"row {index}: question mismatch")
        if prediction.get("reference_answer") not in (None, source.get("answer")):
            errors.append(f"row {index}: reference mismatch")
    report = {
        "status": "passed" if not errors else "failed",
        "route": args.route,
        "rows": len(predictions),
        "annotations": str(args.annotations),
        "predictions": str(args.predictions),
        "errors": errors[:100],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

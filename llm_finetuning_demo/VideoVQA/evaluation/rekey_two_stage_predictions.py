#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


def load(path: Path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def legacy_row_id(row):
    raw = "\0".join((row["video_path"], row["question"], row["answer"]))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = load(Path(args.annotations))
    predictions = load(Path(args.predictions))
    if len(rows) != len(predictions):
        raise ValueError(f"row count mismatch: {len(rows)} != {len(predictions)}")

    new_ids = [row_id(row) for row in rows]
    if len(set(new_ids)) != len(new_ids):
        raise ValueError("new row IDs are not unique")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for index, (row, prediction, new_id) in enumerate(zip(rows, predictions, new_ids)):
            expected_legacy = legacy_row_id(row)
            if prediction.get("id") != expected_legacy:
                raise ValueError(f"row {index}: legacy ID/order mismatch")
            for key in ("video_path", "question"):
                if prediction.get(key) != row.get(key):
                    raise ValueError(f"row {index}: {key} mismatch")
            updated = dict(prediction)
            updated["id"] = new_id
            handle.write(json.dumps(updated, ensure_ascii=False) + "\n")

    print(json.dumps({
        "status": "passed",
        "rows": len(rows),
        "legacy_unique_ids": len({legacy_row_id(row) for row in rows}),
        "new_unique_ids": len(set(new_ids)),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()

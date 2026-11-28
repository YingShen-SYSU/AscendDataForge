#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise TypeError(f"expected JSON array in {path}")
        return rows
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def row_id(row):
    raw = json.dumps(
        [row["video_path"], row["question"], row["answer"], row.get("options", []), row.get("correct_answer")],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    annotations = load(args.annotations)
    expected = [row_id(row) for row in annotations]
    records = []
    for path in args.shards:
        records.extend(load(path))
    by_id = {}
    for record in records:
        rid = str(record.get("id"))
        if rid in by_id:
            raise ValueError(f"duplicate prediction ID: {rid}")
        by_id[rid] = record
    if set(by_id) != set(expected) or len(by_id) != len(expected):
        raise ValueError(f"prediction coverage mismatch: observed={len(by_id)} expected={len(expected)}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for rid in expected:
            handle.write(json.dumps(by_id[rid], ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "rows": len(expected), "shards": len(args.shards), "output": str(output)}))


if __name__ == "__main__":
    main()

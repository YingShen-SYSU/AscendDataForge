#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--stage1")
    parser.add_argument("--stage2")
    parser.add_argument("--expected-rows", type=int, required=True)
    args = parser.parse_args()
    root = Path(args.experiment_root)
    if not args.stage1 and not args.stage2:
        raise ValueError("at least one stage manifest is required")
    stage1 = json.loads(Path(args.stage1).read_text(encoding="utf-8")) if args.stage1 else []
    stage2 = json.loads(Path(args.stage2).read_text(encoding="utf-8")) if args.stage2 else []
    errors = []
    counts = [len(value) for value in (stage1, stage2) if value]
    if any(value != args.expected_rows for value in counts):
        errors.append(f"row count mismatch: {len(stage1)}/{len(stage2)}")
    if stage1 and stage2 and [item["id"] for item in stage1] != [item["id"] for item in stage2]:
        errors.append("stage id/order mismatch")
    for stage_name, records in (("stage1", stage1), ("stage2", stage2)):
        for record in records:
            human, assistant = record["conversations"]
            if human["from"] != "human" or assistant["from"] != "gpt" or not assistant["value"].strip():
                errors.append(f"{stage_name}/{record['id']}: invalid conversation")
            if human["value"].count("<image>") != len(record["image"]):
                errors.append(f"{stage_name}/{record['id']}: image-token mismatch")
            for image in record["image"]:
                if not (root / image).is_file():
                    errors.append(f"{stage_name}/{record['id']}: missing {image}")
    result = {"status": "passed" if not errors else "failed", "stage1_rows": len(stage1), "stage2_rows": len(stage2), "errors": errors[:100]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


EVIDENCE_CUE = "Please provide evidence to help answer the question."
ANSWER_CUE = "Please answer the question with the help of evidence."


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


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def as_posix(*parts):
    return str(PurePosixPath(*parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--route", choices=("a", "b"), required=True)
    parser.add_argument("--selector-manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    parser.add_argument("--evidence-predictions")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existence-check", action="store_true")
    args = parser.parse_args()

    rows = load_jsonl(args.annotations)
    if args.limit:
        rows = rows[: args.limit]
    selector = {}
    if args.route == "b":
        if not args.selector_manifest:
            raise SystemExit("--selector-manifest is required for route b")
        selector = {record["id"]: record for record in load_jsonl(args.selector_manifest)}
    generated_evidence = None
    if args.evidence_predictions:
        prediction_rows = load_jsonl(args.evidence_predictions)
        expected_ids = [row_id(row) for row in rows]
        observed_ids = [str(item.get("id")) for item in prediction_rows]
        if observed_ids != expected_ids or len(observed_ids) != len(set(observed_ids)):
            raise ValueError("evidence predictions do not exactly match annotation IDs/order")
        if any(not str(item.get("prediction", "")).strip() for item in prediction_rows):
            raise ValueError("evidence predictions contain an empty prediction")
        generated_evidence = {
            item["id"]: str(item["prediction"]).strip() for item in prediction_rows
        }
    if args.stage in ("stage2", "both") and generated_evidence is None:
        raise ValueError("Stage 2 requires --evidence-predictions; gold-evidence handoff is disabled")

    experiment_root = Path(args.experiment_root)
    image_root = Path(args.image_root).resolve()
    stage1, stage2, audit = [], [], []
    for row in rows:
        rid = row_id(row)
        if args.route == "a":
            image_values = row["keyframes_path"]
            frame_source = "official_keyframes_path"
        else:
            selected = selector.get(rid)
            if selected is None:
                raise ValueError(f"missing selector record for {rid}")
            image_values = [entry["path"] for entry in selected["selected_frames"]]
            frame_source = "internvl2_1b_qwenlm_0_5b"

        images = []
        for value in image_values:
            path = Path(value)
            resolved = path.resolve() if path.is_absolute() else (image_root / path).resolve()
            images.append(str(resolved))

        if not images:
            raise ValueError(f"no images for {rid}")
        missing = [value for value in images if not Path(value).is_file()]
        if missing and not args.skip_existence_check:
            raise FileNotFoundError(f"{rid}: missing {missing[:3]}")

        image_tokens = "\n".join("<image>" for _ in images)
        common = {"id": rid, "image": images}
        if args.stage in ("stage1", "both"):
            stage1.append(
                {
                    **common,
                    "conversations": [
                        {"from": "human", "value": f"{image_tokens}\n{row['question']}\n{EVIDENCE_CUE}"},
                        {"from": "gpt", "value": row["evidence"]},
                    ],
                }
            )
        if args.stage in ("stage2", "both"):
            evidence = generated_evidence[rid]
            stage2.append(
                {
                    **common,
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"{image_tokens}\n{row['question']}\nEvidence:\n{evidence}\n{ANSWER_CUE}",
                        },
                        {"from": "gpt", "value": row["answer"]},
                    ],
                }
            )
        audit.append(
            {
                "id": rid,
                "video_path": row["video_path"],
                "frame_source": frame_source,
                "images": images,
                "image_count": len(images),
                "evidence_has_obj": "<obj_start>" in row["evidence"] and "<obj_end>" in row["evidence"],
                "evidence_has_box": "<box_start>" in row["evidence"] and "<box_end>" in row["evidence"],
            }
        )

    output = Path(args.output_dir)
    if args.stage in ("stage1", "both"):
        write_json(output / "stage1.json", stage1)
    if args.stage in ("stage2", "both"):
        write_json(output / "stage2.json", stage2)
    with open(output / "manifest_audit.jsonl", "w", encoding="utf-8") as handle:
        for record in audit:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "schema": "videoespresso_llava_generated_evidence_v2",
        "route": args.route,
        "rows": len(rows),
        "unique_videos": len({row["video_path"] for row in rows}),
        "stage": args.stage,
        "image_root": str(image_root),
        "total_image_references": sum(len(item["image"]) for item in (stage1 or stage2)),
        "stage1_cue": EVIDENCE_CUE,
        "stage2_cue": ANSWER_CUE,
        "stage1_target": "evidence",
        "stage2_target": "answer",
        "stage2_evidence_source": "stage1_generated" if generated_evidence is not None else None,
        "stage2_adapter_strategy": "separate Stage2 LoRA from the same frozen base",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Sharded MiniCPM-V2.6 core-frame generation with auditable JSONL outputs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from core_frames_common import (
    load_evidence_predictions,
    patch_minicpm_processor_stats,
    patch_peft_dispatch,
    prompt_text,
    read_rows,
    resolve_images,
    row_id,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--mode", choices=("evidence", "direct_answer", "answer"), required=True
    )
    parser.add_argument("--evidence-predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-slice-nums", type=int, default=1)
    parser.add_argument("--max-input-length", type=int, default=6144)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def worker(args):
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    rows = read_rows(args.annotations)
    evidence = load_evidence_predictions(args.evidence_predictions, rows)
    if args.mode == "answer" and evidence is None:
        raise ValueError("answer inference requires evidence predictions")
    processor = AutoProcessor.from_pretrained(
        str(args.model_path), trust_remote_code=True, local_files_only=True
    )
    patch_minicpm_processor_stats(processor)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path), trust_remote_code=True, local_files_only=True
    )
    base = AutoModel.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = base
    if args.adapter:
        patch_peft_dispatch()
        model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False)
        chat_model = model.get_base_model()
    else:
        chat_model = base
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle, torch.inference_mode():
        for index in range(args.start, args.end):
            row = rows[index]
            paths = resolve_images(row, args.image_root)
            images = [Image.open(path).convert("RGB") for path in paths]
            generated = evidence[row_id(row)] if evidence else None
            user_text = prompt_text(row, args.mode, generated)
            try:
                prediction = chat_model.chat(
                    image=None,
                    msgs=[{"role": "user", "content": [*images, user_text]}],
                    tokenizer=tokenizer,
                    processor=processor,
                    sampling=False,
                    num_beams=1,
                    repetition_penalty=1.0,
                    max_new_tokens=args.max_new_tokens,
                    max_inp_length=args.max_input_length,
                    max_slice_nums=args.max_slice_nums,
                    use_image_id=False,
                ).strip()
            finally:
                for image in images:
                    image.close()
            if not prediction:
                raise ValueError(f"empty prediction at index={index}")
            record = {
                "id": row_id(row),
                "index": index,
                "video_path": row.get("video_path"),
                "frame_paths": [str(path) for path in paths],
                "question": row["question"],
                "prompt": {
                    "mode": args.mode,
                    "user_text": user_text,
                    "chat_user_content": "\n".join(
                        ["<image>"] * len(paths) + [user_text]
                    ),
                },
                "prediction": prediction,
                "model_output": prediction,
                "reference_answer": row.get("answer"),
                "reference_evidence": row.get("evidence"),
                "official_options": row.get("options")
                or row.get("official_options")
                or [],
                "generated_evidence": generated,
                "model": {
                    "backend": "minicpm_v2_6",
                    "base_model": str(args.model_path),
                    "adapter": str(args.adapter) if args.adapter else None,
                },
                "generation": {
                    "do_sample": False,
                    "num_beams": 1,
                    "repetition_penalty": 1.0,
                    "max_new_tokens": args.max_new_tokens,
                    "max_slice_nums": args.max_slice_nums,
                    "max_input_length": args.max_input_length,
                },
            }
            handle.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
            handle.flush()
            print(
                json.dumps(
                    {"index": index, "mode": args.mode, "chars": len(prediction)},
                    sort_keys=True,
                ),
                flush=True,
            )
    return 0


def orchestrate(args):
    rows = read_rows(args.annotations)
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    if not gpus or any(value < 0 for value in gpus):
        raise ValueError("gpus must be comma-separated non-negative integers")
    if args.max_slice_nums <= 0 or args.max_input_length <= 0:
        raise ValueError("MiniCPM input limits must be positive")
    if args.mode == "answer":
        load_evidence_predictions(args.evidence_predictions, rows)
    for row in rows:
        resolve_images(row, args.image_root)
    contract = {
        "status": "dry_run_passed" if args.dry_run else "starting",
        "rows": len(rows),
        "mode": args.mode,
        "gpus": gpus,
        "adapter": str(args.adapter) if args.adapter else None,
        "output": str(args.output),
        "max_slice_nums": args.max_slice_nums,
        "max_input_length": args.max_input_length,
    }
    if args.dry_run:
        print(json.dumps(contract, sort_keys=True))
        return 0
    if args.output.exists():
        raise FileExistsError(args.output)
    parts = Path(str(args.output) + ".parts")
    if parts.exists():
        raise FileExistsError(parts)
    parts.mkdir(parents=True)
    processes = []
    chunk = (len(rows) + len(gpus) - 1) // len(gpus)
    script = Path(__file__).resolve()
    for shard, gpu in enumerate(gpus):
        start = shard * chunk
        end = min(len(rows), start + chunk)
        if start >= end:
            continue
        part = parts / f"part-{shard:03d}.jsonl"
        log_path = parts / f"part-{shard:03d}.log"
        log = log_path.open("x", encoding="utf-8")
        command = [
            sys.executable,
            str(script),
            "--worker",
            "--annotations",
            str(args.annotations),
            "--image-root",
            str(args.image_root),
            "--model-path",
            str(args.model_path),
            "--mode",
            args.mode,
            "--output",
            str(part),
            "--gpus",
            str(gpu),
            "--start",
            str(start),
            "--end",
            str(end),
            "--shard-index",
            str(shard),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--max-slice-nums",
            str(args.max_slice_nums),
            "--max-input-length",
            str(args.max_input_length),
        ]
        if args.adapter:
            command += ["--adapter", str(args.adapter)]
        if args.evidence_predictions:
            command += ["--evidence-predictions", str(args.evidence_predictions)]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        processes.append(
            (
                shard,
                subprocess.Popen(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT
                ),
                log,
                part,
                log_path,
            )
        )
    failures = []
    for shard, process, log, part, log_path in processes:
        code = process.wait()
        log.close()
        if code != 0:
            failures.append(
                {"shard": shard, "exit_code": code, "log": str(log_path)}
            )
    if failures:
        (parts / "FAILED.json").write_text(
            json.dumps(failures, indent=2) + "\n", encoding="utf-8"
        )
        raise RuntimeError(f"inference shards failed: {failures}")
    merged = []
    for _, _, _, part, _ in processes:
        merged.extend(read_rows(part))
    merged.sort(key=lambda item: int(item["index"]))
    expected = [row_id(row) for row in rows]
    observed = [str(item["id"]) for item in merged]
    if observed != expected:
        raise ValueError("merged inference IDs/order mismatch")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for record in merged:
            handle.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
    summary = {
        "status": "passed",
        "rows": len(merged),
        "mode": args.mode,
        "gpus": gpus,
        "output": str(args.output),
        "adapter": str(args.adapter) if args.adapter else None,
        "completed_at": time.time(),
        "max_slice_nums": args.max_slice_nums,
        "max_input_length": args.max_input_length,
    }
    Path(str(args.output) + ".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    shutil.rmtree(parts)
    print(json.dumps(summary, sort_keys=True))
    return 0


def main():
    args = parse_args()
    if args.worker:
        if args.start is None or args.end is None:
            raise ValueError("worker requires start/end")
        return worker(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())

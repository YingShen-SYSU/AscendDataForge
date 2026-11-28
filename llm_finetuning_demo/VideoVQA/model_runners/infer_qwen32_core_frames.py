#!/usr/bin/env python3
"""Auditable multi-GPU generation for non-quantized Qwen2.5-VL-32B."""

import argparse
import json
import os
import time
from pathlib import Path

from qwen_core_frames_common import load_evidence_predictions, prompt_text, read_rows, resolve_images, row_id


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--mode", choices=("evidence", "direct_answer", "answer"), required=True)
    p.add_argument("--evidence-predictions", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--max-new-tokens", type=int, required=True)
    p.add_argument("--min-pixels", type=int, default=100352)
    p.add_argument("--max-pixels", type=int, default=100352)
    p.add_argument("--max-memory-per-gpu", default="21GiB")
    p.add_argument("--strict-stage2", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    gpus = [int(value) for value in a.gpus.split(",") if value.strip()]
    rows = read_rows(a.annotations)
    evidence_deferred = bool(a.dry_run and a.evidence_predictions and not a.evidence_predictions.is_file())
    evidence_map = None if evidence_deferred else load_evidence_predictions(a.evidence_predictions, rows)
    if a.mode == "answer" and evidence_map is None and not evidence_deferred:
        raise ValueError("answer inference requires generated evidence")
    for row in rows:
        resolve_images(row, a.image_root)
    contract = {"status": "dry_run_passed" if a.dry_run else "starting", "rows": len(rows), "mode": a.mode, "gpus": gpus, "evidence_deferred_to_upstream": evidence_deferred}
    if a.dry_run:
        print(json.dumps(contract, sort_keys=True))
        return 0
    if a.output.exists():
        raise FileExistsError(a.output)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    a.output.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(a.model_path), local_files_only=True)
    max_memory = {index: a.max_memory_per_gpu for index in range(len(gpus))}
    model = AutoModelForImageTextToText.from_pretrained(
        str(a.model_path), dtype=torch.bfloat16, device_map="balanced",
        max_memory=max_memory, attn_implementation="sdpa",
        local_files_only=True, low_cpu_mem_usage=True,
    )
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter), is_trainable=False, local_files_only=True)
    model.eval()
    cap_hits = 0
    started = time.time()
    with a.output.open("x", encoding="utf-8") as handle, torch.inference_mode():
        for index, row in enumerate(rows):
            paths = resolve_images(row, a.image_root)
            evidence = evidence_map[row_id(row)] if evidence_map else None
            user_text = prompt_text(row, a.mode, evidence, strict_stage2=a.strict_stage2)
            content = [
                {"type": "image", "image": str(path), "min_pixels": a.min_pixels, "max_pixels": a.max_pixels}
                for path in paths
            ] + [{"type": "text", "text": user_text}]
            messages = [{"role": "user", "content": content}]
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(messages)
            inputs = processor(text=[rendered], images=images, videos=videos, padding=True, return_tensors="pt")
            inputs = inputs.to(model.get_input_embeddings().weight.device)
            generated = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, use_cache=True)
            continuation = generated[:, inputs.input_ids.shape[-1]:]
            tokens = int(continuation.shape[-1])
            cap_hit = tokens >= a.max_new_tokens
            cap_hits += int(cap_hit)
            prediction = processor.batch_decode(continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            if not prediction:
                raise ValueError(f"empty prediction at index {index}")
            record = {
                "id": row_id(row), "index": index, "video_path": row.get("video_path"),
                "frame_paths": [str(path) for path in paths], "question": row["question"],
                "prompt": {"mode": a.mode, "user_text": user_text, "chat_user_content": "\n".join(["<image>"] * len(paths) + [user_text])},
                "prediction": prediction, "model_output": prediction,
                "reference_answer": row.get("answer"),
                "reference_evidence": row.get("evidence_text") or row.get("evidence"),
                "official_options": row.get("options") or row.get("official_options") or [],
                "generated_evidence": evidence,
                "model": {"base_model": str(a.model_path), "adapter": str(a.adapter) if a.adapter else None},
                "generation": {"do_sample": False, "max_new_tokens": a.max_new_tokens, "output_tokens": tokens, "cap_hit": cap_hit},
            }
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(json.dumps({"index": index, "mode": a.mode, "tokens": tokens, "cap_hit": cap_hit}, sort_keys=True), flush=True)
    summary = {
        "status": "passed", "rows": len(rows), "mode": a.mode, "gpus": gpus,
        "adapter": str(a.adapter) if a.adapter else None, "output": str(a.output),
        "cap_hits": cap_hits, "runtime_sec": time.time() - started,
    }
    Path(str(a.output) + ".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

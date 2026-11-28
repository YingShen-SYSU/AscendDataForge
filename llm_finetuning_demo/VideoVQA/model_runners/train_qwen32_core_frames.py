#!/usr/bin/env python3
"""Multi-GPU response-only LoRA training for non-quantized Qwen2.5-VL-32B."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

from qwen_core_frames_common import load_evidence_predictions, read_rows, resolve_images, row_id


STRICT = """Instructions:
- Answer using only claims directly supported by the images or verified observations.
- Do not add unstated actions, intentions, emotions, causes, outcomes, or domain-specific processes.
- Do not treat assumptions contained in the question as verified facts."""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage", choices=("evidence", "answer", "direct_answer"), required=True)
    p.add_argument("--evidence-predictions", type=Path)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--checkpoint-epoch", type=int, action="append", default=[])
    p.add_argument("--gradient-accumulation", type=int, default=4)
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--lora-r", type=int, required=True)
    p.add_argument("--lora-alpha", type=int, required=True)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260828)
    p.add_argument("--gpus", required=True)
    p.add_argument("--min-pixels", type=int, default=100352)
    p.add_argument("--max-pixels", type=int, default=100352)
    p.add_argument("--max-memory-per-gpu", default="21GiB")
    p.add_argument("--max-updates", type=int)
    p.add_argument("--disable-gradient-clipping", action="store_true")
    p.add_argument("--strict-stage2", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def prompt_text(row, stage, evidence, strict):
    question = str(row["question"])
    if stage == "evidence":
        return f"{question}\nPlease provide evidence to help answer the question."
    if stage == "direct_answer":
        return f"{question}\nPlease answer the question."
    text = f"{question}\nEvidence:\n{evidence}\nPlease answer the question with the help of evidence."
    return f"{text}\n\n{STRICT}" if strict else text


def target_text(row, stage):
    if stage == "evidence":
        value = row.get("evidence_text") or row.get("evidence")
    else:
        value = row.get("answer")
    value = str(value or "").strip()
    if not value:
        raise ValueError(f"empty {stage} target for {row_id(row)}")
    return value


def tensor_hash(tensor):
    import torch
    raw = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def raw_grad_norm(parameters):
    import torch
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            value = float(torch.linalg.vector_norm(parameter.grad.detach().float()).cpu())
            total += value * value
    return math.sqrt(total)


def validate_adapter(path):
    import torch
    from safetensors.torch import load_file
    count = 0
    for file in sorted(path.glob("*.safetensors")):
        for name, tensor in load_file(str(file), device="cpu").items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"non-finite adapter tensor: {name}")
            count += 1
    if count <= 0:
        raise RuntimeError(f"no adapter tensors in {path}")
    return count


def encode(processor, vision, row, image_root, stage, evidence_map, min_pixels, max_pixels, strict):
    paths = resolve_images(row, image_root)
    evidence = evidence_map[row_id(row)] if evidence_map else None
    content = [
        {"type": "image", "image": str(path), "min_pixels": min_pixels, "max_pixels": max_pixels}
        for path in paths
    ]
    content.append({"type": "text", "text": prompt_text(row, stage, evidence, strict)})
    prompt = [{"role": "user", "content": content}]
    full = prompt + [{"role": "assistant", "content": [{"type": "text", "text": target_text(row, stage)}]}]
    prompt_value = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    full_value = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
    images, videos = vision(full)
    shared = {"images": images, "videos": videos, "padding": True, "return_tensors": "pt"}
    encoded = processor(text=[full_value], **shared)
    prompt_length = int(processor(text=[prompt_value], **shared).input_ids.shape[-1])
    labels = encoded.input_ids.clone()
    labels[:, :prompt_length] = -100
    tokens = int((labels != -100).sum())
    if tokens <= 0:
        raise RuntimeError("empty response labels")
    encoded["labels"] = labels
    return encoded, len(paths), tokens


def main():
    a = parse_args()
    gpus = [int(value) for value in a.gpus.split(",") if value.strip()]
    if len(gpus) < 2 or a.epochs <= 0 or a.gradient_accumulation <= 0:
        raise ValueError("invalid multi-GPU training schedule")
    if a.max_updates is not None and a.max_updates <= 0:
        raise ValueError("--max-updates must be positive")
    if not a.disable_gradient_clipping:
        raise ValueError("this experiment requires --disable-gradient-clipping")
    if any(epoch < 1 or epoch > a.epochs for epoch in a.checkpoint_epoch):
        raise ValueError("checkpoint epoch outside training range")
    rows = read_rows(a.annotations)
    evidence_deferred = bool(a.dry_run and a.evidence_predictions and not a.evidence_predictions.is_file())
    evidence_map = None if evidence_deferred else load_evidence_predictions(a.evidence_predictions, rows)
    if a.stage == "answer" and evidence_map is None and not evidence_deferred:
        raise ValueError("answer training requires generated evidence")
    for row in rows:
        resolve_images(row, a.image_root)
        target_text(row, a.stage)
    contract = {
        "status": "dry_run_passed" if a.dry_run else "starting",
        "rows": len(rows), "stage": a.stage, "epochs": a.epochs,
        "planned_updates": min(
            math.ceil(len(rows) / a.gradient_accumulation) * a.epochs,
            a.max_updates or math.inf,
        ),
        "gpus": gpus, "learning_rate": a.learning_rate,
        "gradient_clipping": False, "checkpoint_epochs": sorted(set(a.checkpoint_epoch)),
        "evidence_deferred_to_upstream": evidence_deferred,
    }
    if a.dry_run:
        print(json.dumps(contract, sort_keys=True))
        return 0
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for key in ("TMPDIR", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "XDG_CACHE_HOME"):
        os.environ.setdefault(key, str(a.output_dir / "cache" / key.lower()))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if torch.cuda.device_count() != len(gpus):
        raise RuntimeError(f"visible GPU mismatch: {torch.cuda.device_count()} != {len(gpus)}")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    processor = AutoProcessor.from_pretrained(str(a.model_path), local_files_only=True)
    max_memory = {index: a.max_memory_per_gpu for index in range(len(gpus))}
    model = AutoModelForImageTextToText.from_pretrained(
        str(a.model_path), dtype=torch.bfloat16, device_map="balanced",
        max_memory=max_memory, attn_implementation="sdpa",
        local_files_only=True, low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = sorted({
        name for name, _ in model.named_modules()
        if "visual" not in name.casefold() and name.rsplit(".", 1)[-1] in suffixes
    })
    if not targets:
        raise RuntimeError("no language LoRA targets")
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
        target_modules=targets, bias="none", task_type="CAUSAL_LM",
    ))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    initial = {name: tensor_hash(value) for name, value in trainable.items()}
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=a.learning_rate, foreach=False)
    metrics_path = a.output_dir / "step_metrics.jsonl"
    update = 0
    examples_seen = 0
    started = time.time()
    model.train()
    visual = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
    if visual is not None:
        visual.eval()
    optimizer.zero_grad(set_to_none=True)
    with metrics_path.open("x", encoding="utf-8") as handle:
        for epoch in range(1, a.epochs + 1):
            order = list(range(len(rows)))
            random.Random(a.seed + epoch - 1).shuffle(order)
            for offset in range(0, len(order), a.gradient_accumulation):
                indices = order[offset:offset + a.gradient_accumulation]
                losses = []
                images = 0
                tokens = 0
                tick = time.time()
                for index in indices:
                    encoded, nimages, ntokens = encode(
                        processor, process_vision_info, rows[index], a.image_root, a.stage,
                        evidence_map, a.min_pixels, a.max_pixels, a.strict_stage2,
                    )
                    encoded = encoded.to(model.get_input_embeddings().weight.device)
                    loss = model(**encoded, use_cache=False).loss
                    scalar = float(loss.detach().float().cpu())
                    if not math.isfinite(scalar):
                        raise FloatingPointError(f"non-finite loss before update {update + 1}")
                    (loss / len(indices)).backward()
                    losses.append(scalar)
                    images += nimages
                    tokens += ntokens
                    del encoded, loss
                grad_norm = raw_grad_norm(trainable.values())
                if not math.isfinite(grad_norm) or grad_norm <= 0:
                    raise FloatingPointError(f"invalid grad norm before update {update + 1}: {grad_norm}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                examples_seen += len(indices)
                record = {
                    "update": update, "epoch": epoch, "mean_loss": sum(losses) / len(losses),
                    "grad_norm": grad_norm, "gradient_clipping": False,
                    "learning_rate": a.learning_rate, "examples_seen": examples_seen,
                    "images": images, "target_tokens": tokens, "runtime_sec": time.time() - tick,
                }
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                print(json.dumps(record, sort_keys=True), flush=True)
                if a.max_updates is not None and update >= a.max_updates:
                    break
            if epoch in set(a.checkpoint_epoch):
                checkpoint = a.output_dir / "checkpoints" / f"epoch-{epoch}"
                model.save_pretrained(checkpoint, safe_serialization=True)
                processor.save_pretrained(checkpoint)
                validate_adapter(checkpoint)
            if a.max_updates is not None and update >= a.max_updates:
                break
    changed = sum(initial[name] != tensor_hash(value) for name, value in trainable.items())
    if changed <= 0:
        raise RuntimeError("no LoRA tensor changed")
    adapter = a.output_dir / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    processor.save_pretrained(adapter)
    adapter_tensors = validate_adapter(adapter)
    summary = {
        "status": "passed", "stage": a.stage, "updates": update, "epochs": a.epochs,
        "examples_seen": examples_seen, "gpus": gpus, "learning_rate": a.learning_rate,
        "gradient_clipping": False, "lora_r": a.lora_r, "lora_alpha": a.lora_alpha,
        "trainable_tensors": len(trainable), "changed_tensors": changed,
        "adapter_tensors": adapter_tensors, "adapter": str(adapter),
        "checkpoint_epochs": sorted(set(a.checkpoint_epoch)), "runtime_sec": time.time() - started,
    }
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.output_dir / "TRAINING_COMPLETE").write_text(f"{update}\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Response-only MiniCPM-V2.6 LoRA training on frozen core-frame images."""

import argparse
import hashlib
import json
import math
import os
import random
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
    target_text,
)


TARGETS = (
    r".*llm\.model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))$"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("evidence", "answer", "direct_answer"), required=True
    )
    parser.add_argument("--evidence-predictions", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--disable-gradient-clipping", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--optimizer-device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--max-slice-nums", type=int, default=1)
    parser.add_argument("--max-input-length", type=int, default=6144)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def tensor_hash(tensor):
    import torch

    value = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


def unmodified_grad_norm(parameters):
    import torch

    total = torch.zeros((), dtype=torch.float64, device="cuda")
    for parameter in parameters:
        if parameter.grad is not None:
            norm = torch.linalg.vector_norm(parameter.grad.detach().float()).double()
            total += norm * norm
    return torch.sqrt(total).float()


def encode(
    processor,
    tokenizer,
    row,
    image_root,
    stage,
    evidence_map,
    max_slice_nums,
    max_input_length,
):
    from PIL import Image

    paths = resolve_images(row, image_root)
    images = [Image.open(path).convert("RGB") for path in paths]
    generated = evidence_map[row_id(row)] if evidence_map is not None else None
    user_text = prompt_text(row, stage, generated)
    user_content = "\n".join(["(<image>./</image>)"] * len(images) + [user_text])
    prompt_messages = [{"role": "user", "content": user_content}]
    full_messages = [
        *prompt_messages,
        {"role": "assistant", "content": target_text(row, stage)},
    ]
    prompt_value = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_value = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    try:
        shared = {
            "images": [images],
            "max_slice_nums": max_slice_nums,
            "use_image_id": False,
            "return_tensors": "pt",
            "max_length": max_input_length,
        }
        encoded = processor([full_value], **shared)
        prompt_encoded = processor([prompt_value], **shared)
    finally:
        for image in images:
            image.close()
    prompt_length = int(prompt_encoded.input_ids.shape[-1])
    labels = encoded.input_ids.clone().long()
    labels[:, :prompt_length] = -100
    encoded["input_ids"] = encoded.input_ids.long()
    encoded["attention_mask"] = encoded.attention_mask.long()
    encoded["position_ids"] = (
        encoded.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
    )
    targets = int((labels != -100).sum())
    if targets <= 0:
        raise ValueError("empty response target")
    return encoded, labels, len(paths), targets


def validate_adapter(adapter_dir):
    import torch
    from safetensors.torch import load_file

    files = sorted(adapter_dir.glob("*.safetensors"))
    if not files:
        raise RuntimeError("adapter has no safetensors file")
    count = 0
    for path in files:
        for name, tensor in load_file(str(path), device="cpu").items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"non-finite adapter tensor: {name}")
            count += 1
    if count <= 0:
        raise RuntimeError("adapter has no tensors")
    return count


def main():
    args = parse_args()
    rows = read_rows(args.annotations)
    if args.epochs <= 0 or args.gradient_accumulation <= 0:
        raise ValueError("epochs and gradient accumulation must be positive")
    if args.max_updates is not None and args.max_updates <= 0:
        raise ValueError("max updates must be positive")
    if args.max_slice_nums <= 0 or args.max_input_length <= 0:
        raise ValueError("MiniCPM input limits must be positive")
    if not args.disable_gradient_clipping and args.max_grad_norm <= 0:
        raise ValueError("max grad norm must be positive")
    evidence_map = load_evidence_predictions(args.evidence_predictions, rows)
    if args.stage == "answer" and evidence_map is None:
        raise ValueError("answer training requires --evidence-predictions")
    for row in rows:
        resolve_images(row, args.image_root)
    planned = math.ceil(
        len(rows) * args.epochs / args.gradient_accumulation
    )
    if args.max_updates is not None:
        planned = min(planned, args.max_updates)
    contract = {
        "status": "dry_run_passed" if args.dry_run else "starting",
        "manifest_rows": len(rows),
        "epochs": args.epochs,
        "planned_updates": planned,
        "stage": args.stage,
        "gradient_clipping": not args.disable_gradient_clipping,
        "max_grad_norm": None
        if args.disable_gradient_clipping
        else args.max_grad_norm,
        "evidence_source": "stage1_generated" if evidence_map else None,
        "max_slice_nums": args.max_slice_nums,
        "max_input_length": args.max_input_length,
        "lora_targets": "language_only",
    }
    if args.dry_run:
        print(json.dumps(contract, sort_keys=True))
        return 0
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for key in (
        "TMPDIR",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
    ):
        os.environ.setdefault(key, str(args.output_dir / "cache" / key.lower()))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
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
    base.llm.config.use_cache = False
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    patch_peft_dispatch()
    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGETS,
        ),
    )
    base.llm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base.llm.enable_input_require_grads()
    trainable = {
        name: value for name, value in model.named_parameters() if value.requires_grad
    }
    if not trainable:
        raise RuntimeError("LoRA selected no trainable parameters")
    if any("vpm" in name or "resampler" in name for name in trainable):
        raise RuntimeError("language-only LoRA unexpectedly selected visual parameters")
    initial = {name: tensor_hash(value) for name, value in trainable.items()}
    gpu_parameters = list(trainable.values())
    if args.optimizer_device == "cpu":
        optimizer_parameters = [
            torch.nn.Parameter(value.detach().cpu(), requires_grad=True)
            for value in gpu_parameters
        ]
    else:
        optimizer_parameters = gpu_parameters
    optimizer = torch.optim.AdamW(optimizer_parameters, lr=args.learning_rate)
    model.train()
    base.vpm.eval()
    optimizer.zero_grad(set_to_none=True)
    metrics_path = args.output_dir / "step_metrics.jsonl"
    update = 0
    examples_seen = 0
    started = time.time()
    stop_reason = "epochs_completed"
    with metrics_path.open("x", encoding="utf-8") as handle:
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(rows)))
            random.Random(args.seed + epoch - 1).shuffle(order)
            for offset in range(0, len(order), args.gradient_accumulation):
                if args.max_updates is not None and update >= args.max_updates:
                    stop_reason = "max_updates_reached"
                    break
                indices = order[offset : offset + args.gradient_accumulation]
                losses = []
                image_count = 0
                token_count = 0
                tick = time.time()
                for index in indices:
                    encoded, labels, nimages, ntokens = encode(
                        processor,
                        tokenizer,
                        rows[index],
                        args.image_root,
                        args.stage,
                        evidence_map,
                        args.max_slice_nums,
                        args.max_input_length,
                    )
                    encoded = encoded.to(next(base.parameters()).device)
                    labels = labels.to(next(base.parameters()).device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model.base_model(
                            data=encoded, labels=labels, use_cache=False
                        ).loss
                    if loss is None or not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"non-finite loss before update={update + 1}"
                        )
                    (loss / len(indices)).backward()
                    losses.append(float(loss.detach()))
                    image_count += nimages
                    token_count += ntokens
                    del encoded, labels, loss
                raw_grad_norm = unmodified_grad_norm(trainable.values())
                if not torch.isfinite(raw_grad_norm):
                    raise FloatingPointError(
                        f"non-finite grad before update={update + 1}"
                    )
                if not args.disable_gradient_clipping:
                    torch.nn.utils.clip_grad_norm_(
                        trainable.values(), args.max_grad_norm
                    )
                if args.optimizer_device == "cpu":
                    for source, target in zip(gpu_parameters, optimizer_parameters):
                        target.grad = source.grad.detach().cpu()
                    optimizer.step()
                    for target, source in zip(optimizer_parameters, gpu_parameters):
                        source.data.copy_(target.data.to(source.device))
                    optimizer.zero_grad(set_to_none=True)
                    for source in gpu_parameters:
                        source.grad = None
                else:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                update += 1
                examples_seen += len(indices)
                record = {
                    "update": update,
                    "epoch": epoch,
                    "mean_loss": sum(losses) / len(losses),
                    "grad_norm": float(raw_grad_norm),
                    "gradient_clipping": not args.disable_gradient_clipping,
                    "max_grad_norm": None
                    if args.disable_gradient_clipping
                    else args.max_grad_norm,
                    "optimizer": "adamw",
                    "optimizer_device": args.optimizer_device,
                    "learning_rate": args.learning_rate,
                    "examples_seen": examples_seen,
                    "images": image_count,
                    "target_tokens": token_count,
                    "runtime_sec": time.time() - tick,
                }
                handle.write(
                    json.dumps(record, allow_nan=False, sort_keys=True) + "\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
                print(json.dumps(record, sort_keys=True), flush=True)
            if stop_reason == "max_updates_reached":
                break
    changed = sum(
        initial[name] != tensor_hash(value) for name, value in trainable.items()
    )
    if changed <= 0:
        raise RuntimeError("no LoRA tensor changed")
    adapter = args.output_dir / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    adapter_tensors = validate_adapter(adapter)
    summary = {
        "status": "passed",
        "stop_reason": stop_reason,
        "updates": update,
        "epochs": args.epochs,
        "examples_seen": examples_seen,
        "changed_tensors": changed,
        "adapter_tensors": adapter_tensors,
        "trainable_tensors": len(trainable),
        "runtime_sec": time.time() - started,
        "adapter": str(adapter),
        "gpu_physical_index": args.gpu,
        "gpu": torch.cuda.get_device_name(0),
        "gradient_clipping": not args.disable_gradient_clipping,
        "max_grad_norm": None
        if args.disable_gradient_clipping
        else args.max_grad_norm,
        "optimizer": "adamw",
        "optimizer_device": args.optimizer_device,
        "evidence_source": "stage1_generated" if evidence_map else None,
        "max_slice_nums": args.max_slice_nums,
        "max_input_length": args.max_input_length,
        "lora_targets": "language_only",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    marker = (
        "MAX_UPDATES_REACHED"
        if stop_reason == "max_updates_reached"
        else "TRAINING_COMPLETE"
    )
    (args.output_dir / marker).write_text(f"{update}\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Response-only BF16 Qwen-VL MM-LoRA SFT for frozen formal-v0.2.4."""

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path


OPEN_PROMPT = "Answer the question using the image. Return only the short answer.\nQuestion: {question}"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def force_default_lora_dispatch(model):
    if getattr(model, "quantization_method", None) is not None or getattr(model.config, "quantization_config", None) is not None:
        return False
    from peft.tuners.lora.model import LoraModel, dispatch_default

    def default_only(config, adapter_name, target, **kwargs):
        value = dispatch_default(target, adapter_name, config=config, **kwargs)
        if value is None:
            raise TypeError(type(target))
        return value

    LoraModel._create_new_module = staticmethod(default_only)
    return True


def prepare(processor, row, device):
    import torch
    from PIL import Image

    with Image.open(row["image_path"]) as source:
        image = source.convert("RGB")
    prompt_text = row["sft_prompt"] if "sft_prompt" in row else OPEN_PROMPT.format(question=row["question"])
    user = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt_text},
    ]}]
    full_messages = user + [{"role": "assistant", "content": [
        {"type": "text", "text": str(row["sft_target"])}
    ]}]
    try:
        prompt = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
        prompt_inputs = processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
        full = processor(text=[full_text], images=[image], padding=True, return_tensors="pt")
    finally:
        image.close()
    prompt_n = int(prompt_inputs["attention_mask"][0].sum())
    full_n = int(full["attention_mask"][0].sum())
    if not 0 < prompt_n < full_n or not torch.equal(
        prompt_inputs["input_ids"][0, :prompt_n], full["input_ids"][0, :prompt_n]
    ):
        raise RuntimeError(f"response boundary mismatch {prompt_n}/{full_n}")
    labels = full["input_ids"].clone()
    labels[full["attention_mask"] == 0] = -100
    labels[:, :prompt_n] = -100
    moved = {key: value.to(device) if hasattr(value, "to") else value for key, value in full.items()}
    return moved, labels.to(device), prompt_n, full_n - prompt_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--language-lr", type=float, default=1e-5)
    parser.add_argument("--visual-lr", type=float, default=2e-6)
    parser.add_argument("--merger-lr", type=float, default=2e-6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.epochs < 1 or args.gradient_accumulation < 1:
        raise ValueError("invalid schedule")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_rows is not None:
        rows = rows[:args.max_rows]
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("empty or duplicate manifest")
    if any("sft_target" not in row for row in rows):
        raise ValueError("manifest is missing sft_target")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if inventory.get("status") != "passed" or inventory.get("model_config_sha256") != sha256(args.model / "config.json"):
        raise ValueError("inventory/model contract failed")
    target_family = {item["name"]: item["family"] for item in inventory["targets"]}
    target_modules = sorted(target_family)

    args.output.mkdir(parents=True)
    (args.output / "status").write_text("running\n", encoding="utf-8")
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    run_config.update({
        "manifest_sha256": sha256(args.manifest),
        "inventory_sha256": sha256(args.inventory),
        "model_config_sha256": sha256(args.model / "config.json"),
        "prompt": "row.sft_prompt if present, otherwise OPEN_PROMPT",
        "target_field": "sft_target",
    })
    (args.output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28
    )
    base = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    patched = force_default_lora_dispatch(base)
    if args.init_adapter is not None:
        model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
            inference_mode=False,
        ))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    families = {}
    for name, _ in trainable:
        matches = {family for target, family in target_family.items() if target in name}
        if len(matches) != 1:
            raise RuntimeError(f"cannot classify trainable tensor: {name} {matches}")
        families[name] = matches.pop()
    counts = Counter(families.values())
    if set(counts) != {"language", "visual_blocks", "merger"}:
        raise RuntimeError(f"incomplete trainable scope {dict(counts)}")
    before = {name: value.detach().float().cpu().clone() for name, value in trainable}
    groups = []
    for family_name, lr in (
        ("language", args.language_lr),
        ("visual_blocks", args.visual_lr),
        ("merger", args.merger_lr),
    ):
        groups.append({
            "params": [value for name, value in trainable if families[name] == family_name],
            "lr": lr,
            "family": family_name,
        })
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    total_micro = len(rows) * args.epochs
    total_updates = math.ceil(total_micro / args.gradient_accumulation)
    warmup_steps = 0 if total_updates < 10 else math.ceil(total_updates * 0.03)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_updates)
    order = []
    for epoch in range(args.epochs):
        indices = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(indices)
        order.extend((epoch + 1, index) for index in indices)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    losses, updates, micro = [], 0, 0
    started = time.time()
    with (args.output / "step_metrics.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for position, (epoch, index) in enumerate(order, 1):
            row = rows[index]
            inputs, labels, prompt_n, target_n = prepare(processor, row, model.device)
            loss = model(**inputs, labels=labels, use_cache=False).loss
            scalar = float(loss.detach().float().cpu())
            if not math.isfinite(scalar):
                raise FloatingPointError("non-finite loss")
            (loss / args.gradient_accumulation).backward()
            losses.append(scalar)
            micro += 1
            should_step = micro % args.gradient_accumulation == 0 or position == len(order)
            if should_step:
                grad_norm = float(torch.nn.utils.clip_grad_norm_([value for _, value in trainable], 1.0).detach().float().cpu())
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("non-finite grad")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
            record = {
                "position": position,
                "epoch": epoch,
                "sample_id": row["sample_id"],
                "loss": scalar,
                "prompt_tokens": prompt_n,
                "target_tokens": target_n,
                "optimizer_step": updates,
                "stepped": should_step,
            }
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            del inputs, labels, loss

    changed, finite = Counter(), Counter()
    for name, value in trainable:
        current = value.detach().float().cpu()
        family_name = families[name]
        finite[family_name] += int(torch.isfinite(current).all())
        changed[family_name] += int(not torch.equal(current, before[name]))
    if any(changed[name] == 0 or finite[name] != counts[name] for name in counts):
        raise RuntimeError(f"parameter integrity failed changed={dict(changed)} finite={dict(finite)}")
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    processor.save_pretrained(adapter)
    unloaded = model.unload()
    reloaded = PeftModel.from_pretrained(unloaded, str(adapter), is_trainable=False, local_files_only=True)
    reload_count = sum("lora_" in name for name, _ in reloaded.named_parameters())
    result = {
        "status": "passed",
        "algorithm": "formal-v024-generic-qwen-vl-mm-lora-response-only-ce-v1",
        "model_type": inventory.get("model_type"),
        "rows": len(rows),
        "epochs": args.epochs,
        "micro_steps": micro,
        "optimizer_steps": updates,
        "warmup_steps": warmup_steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": sum(losses) / len(losses),
        "trainable_tensors": len(trainable),
        "trainable_tensor_groups": dict(counts),
        "changed_tensor_groups": dict(changed),
        "finite_tensor_groups": dict(finite),
        "reloaded_lora_parameter_tensors": reload_count,
        "manifest_sha256": sha256(args.manifest),
        "inventory_sha256": sha256(args.inventory),
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "dispatch_patch": patched,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.time() - started,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "status").write_text("passed\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

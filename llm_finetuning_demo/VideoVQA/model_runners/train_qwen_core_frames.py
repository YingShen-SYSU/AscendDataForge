#!/usr/bin/env python3
"""Response-only Qwen2.5-VL LoRA training on frozen core-frame images."""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path

from qwen_core_frames_common import load_evidence_predictions, patch_peft_dispatch, prompt_text, read_rows, resolve_images, row_id, target_text

TARGETS = r".*language_model.*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True); p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage", choices=("evidence", "answer", "direct_answer"), required=True); p.add_argument("--evidence-predictions", type=Path)
    p.add_argument("--epochs", type=int, default=1); p.add_argument("--max-updates", type=int); p.add_argument("--gradient-accumulation", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=2e-5); p.add_argument("--max-grad-norm", type=float, default=1.0); p.add_argument("--disable-gradient-clipping", action="store_true")
    p.add_argument("--lora-r", type=int, default=16); p.add_argument("--lora-alpha", type=int, default=32); p.add_argument("--lora-dropout", type=float, default=.05)
    p.add_argument("--seed", type=int, default=20260822); p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--optimizer-device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--min-pixels", type=int, default=100352); p.add_argument("--max-pixels", type=int, default=151200); p.add_argument("--dry-run", action="store_true")
    return p.parse_args()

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

def encode(processor, vision, row, root, stage, evidence_map, min_pixels, max_pixels):
    paths = resolve_images(row, root)
    content = [{"type":"image", "image":str(path), "min_pixels":min_pixels, "max_pixels":max_pixels} for path in paths]
    generated = evidence_map[row_id(row)] if evidence_map is not None else None
    content.append({"type":"text", "text":prompt_text(row, stage, generated)})
    prompt = [{"role":"user", "content":content}]
    full = [*prompt, {"role":"assistant", "content":[{"type":"text", "text":target_text(row, stage)}]}]
    prompt_value = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    full_value = processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
    image_inputs, video_inputs = vision(full)
    shared = {"images":image_inputs, "videos":video_inputs, "padding":True, "return_tensors":"pt"}
    encoded = processor(text=[full_value], **shared)
    prompt_length = int(processor(text=[prompt_value], **shared).input_ids.shape[-1])
    labels = encoded.input_ids.clone(); labels[:, :prompt_length] = -100; encoded["labels"] = labels
    targets = int((labels != -100).sum())
    if targets <= 0: raise ValueError("empty response target")
    return encoded, len(paths), targets

def validate_adapter(adapter_dir):
    import torch
    from safetensors.torch import load_file
    files = sorted(adapter_dir.glob("*.safetensors"))
    if not files: raise RuntimeError("adapter has no safetensors file")
    count = 0
    for path in files:
        for name, tensor in load_file(str(path), device="cpu").items():
            if not torch.isfinite(tensor).all(): raise FloatingPointError(f"non-finite adapter tensor: {name}")
            count += 1
    if count <= 0: raise RuntimeError("adapter has no tensors")
    return count

def main():
    a = parse_args(); rows = read_rows(a.annotations)
    if a.epochs <= 0 or a.gradient_accumulation <= 0: raise ValueError("epochs and gradient accumulation must be positive")
    if a.max_updates is not None and a.max_updates <= 0: raise ValueError("max updates must be positive")
    if not a.disable_gradient_clipping and a.max_grad_norm <= 0: raise ValueError("max grad norm must be positive")
    evidence_map = load_evidence_predictions(a.evidence_predictions, rows)
    if a.stage == "answer" and evidence_map is None: raise ValueError("answer training requires --evidence-predictions")
    for row in rows: resolve_images(row, a.image_root)
    planned = math.ceil(len(rows) * a.epochs / a.gradient_accumulation)
    if a.max_updates is not None: planned = min(planned, a.max_updates)
    contract = {"status":"dry_run_passed" if a.dry_run else "starting", "manifest_rows":len(rows), "epochs":a.epochs, "planned_updates":planned, "stage":a.stage, "gradient_clipping":not a.disable_gradient_clipping, "max_grad_norm":None if a.disable_gradient_clipping else a.max_grad_norm, "evidence_source":"stage1_generated" if evidence_map else None}
    if a.dry_run: print(json.dumps(contract, sort_keys=True)); return 0
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True); os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for key in ("TMPDIR","HF_HOME","HUGGINGFACE_HUB_CACHE","TORCH_HOME","TRITON_CACHE_DIR","XDG_CACHE_HOME"):
        os.environ.setdefault(key, str(a.output_dir/"cache"/key.lower())); Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    import torch
    from peft import LoraConfig, get_peft_model
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    random.seed(a.seed); torch.manual_seed(a.seed)
    processor = AutoProcessor.from_pretrained(str(a.model_path), trust_remote_code=True, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(str(a.model_path), dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa", trust_remote_code=True, local_files_only=True, low_cpu_mem_usage=True)
    model.config.use_cache = False
    for parameter in model.parameters(): parameter.requires_grad_(False)
    visual = getattr(model,"visual",None) or getattr(getattr(model,"model",None),"visual",None)
    if visual is None: raise RuntimeError("missing visual tower")
    for parameter in visual.parameters(): parameter.requires_grad_(False)
    patch_peft_dispatch()
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules=TARGETS))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False}); model.enable_input_require_grads()
    trainable = {name:value for name,value in model.named_parameters() if value.requires_grad}; initial = {name:tensor_hash(value) for name,value in trainable.items()}
    gpu_parameters = list(trainable.values())
    if a.optimizer_device == "cpu":
        optimizer_parameters = [torch.nn.Parameter(value.detach().cpu(), requires_grad=True) for value in gpu_parameters]
    else:
        optimizer_parameters = gpu_parameters
    optimizer = torch.optim.AdamW(optimizer_parameters, lr=a.learning_rate); model.train(); visual.eval(); optimizer.zero_grad(set_to_none=True)
    metrics = a.output_dir/"step_metrics.jsonl"; update = 0; examples_seen = 0; started = time.time(); stop_reason = "epochs_completed"
    with metrics.open("x", encoding="utf-8") as handle:
        for epoch in range(1, a.epochs+1):
            order = list(range(len(rows))); random.Random(a.seed+epoch-1).shuffle(order)
            for offset in range(0, len(order), a.gradient_accumulation):
                if a.max_updates is not None and update >= a.max_updates: stop_reason = "max_updates_reached"; break
                indices = order[offset:offset+a.gradient_accumulation]; losses=[]; image_count=0; token_count=0; tick=time.time()
                for index in indices:
                    encoded,nimages,ntokens = encode(processor, process_vision_info, rows[index], a.image_root, a.stage, evidence_map, a.min_pixels, a.max_pixels)
                    encoded = encoded.to(next(model.parameters()).device)
                    with torch.autocast("cuda", dtype=torch.bfloat16): loss = model(**encoded, use_cache=False).loss
                    if loss is None or not torch.isfinite(loss): raise FloatingPointError(f"non-finite loss before update={update+1}")
                    (loss/len(indices)).backward(); losses.append(float(loss.detach())); image_count += nimages; token_count += ntokens; del encoded,loss
                raw_grad_norm = unmodified_grad_norm(trainable.values())
                if not torch.isfinite(raw_grad_norm): raise FloatingPointError(f"non-finite grad before update={update+1}")
                if not a.disable_gradient_clipping: torch.nn.utils.clip_grad_norm_(trainable.values(), a.max_grad_norm)
                if a.optimizer_device == "cpu":
                    for source,target in zip(gpu_parameters,optimizer_parameters): target.grad = source.grad.detach().cpu()
                    optimizer.step()
                    for target,source in zip(optimizer_parameters,gpu_parameters): source.data.copy_(target.data.to(source.device))
                    optimizer.zero_grad(set_to_none=True)
                    for source in gpu_parameters: source.grad = None
                else:
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                update += 1; examples_seen += len(indices)
                record={"update":update,"epoch":epoch,"mean_loss":sum(losses)/len(losses),"grad_norm":float(raw_grad_norm),"gradient_clipping":not a.disable_gradient_clipping,"max_grad_norm":None if a.disable_gradient_clipping else a.max_grad_norm,"optimizer":"adamw","optimizer_device":a.optimizer_device,"learning_rate":a.learning_rate,"examples_seen":examples_seen,"images":image_count,"target_tokens":token_count,"runtime_sec":time.time()-tick}
                handle.write(json.dumps(record,allow_nan=False,sort_keys=True)+"\n"); handle.flush(); os.fsync(handle.fileno()); print(json.dumps(record,sort_keys=True),flush=True)
            if stop_reason == "max_updates_reached": break
    changed = sum(initial[name] != tensor_hash(value) for name,value in trainable.items())
    if changed <= 0: raise RuntimeError("no LoRA tensor changed")
    adapter = a.output_dir/"adapter"; model.save_pretrained(adapter,safe_serialization=True); adapter_tensors=validate_adapter(adapter)
    summary={"status":"passed","stop_reason":stop_reason,"updates":update,"epochs":a.epochs,"examples_seen":examples_seen,"changed_tensors":changed,"adapter_tensors":adapter_tensors,"runtime_sec":time.time()-started,"adapter":str(adapter),"gpu_physical_index":a.gpu,"gpu":torch.cuda.get_device_name(0),"gradient_clipping":not a.disable_gradient_clipping,"max_grad_norm":None if a.disable_gradient_clipping else a.max_grad_norm,"optimizer":"adamw","optimizer_device":a.optimizer_device,"evidence_source":"stage1_generated" if evidence_map else None}
    (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    marker="MAX_UPDATES_REACHED" if stop_reason=="max_updates_reached" else "TRAINING_COMPLETE"; (a.output_dir/marker).write_text(f"{update}\n",encoding="utf-8")
    print(json.dumps(summary,sort_keys=True),flush=True); return 0

if __name__ == "__main__": raise SystemExit(main())

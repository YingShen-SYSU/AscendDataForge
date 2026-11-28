#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer

from llava.constants import IMAGE_TOKEN_INDEX
from llava.mm_utils import tokenizer_image_token
from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM


EVIDENCE_CUE = "Please provide evidence to help answer the question."
ANSWER_CUE = "Please answer the question with the help of evidence."


def load_records(path):
    with open(path, "r", encoding="utf-8") as handle:
        if str(path).endswith(".json"):
            value = json.load(handle)
            if not isinstance(value, list):
                raise ValueError("JSON input must contain a list")
            return value
        return [json.loads(line) for line in handle if line.strip()]


def row_id(row):
    # Official bench_hard contains distinct rows that share video/question/answer
    # but differ in the option set.  Include the closed-ended contract so every
    # frozen evaluation row has a stable, collision-free identity.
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


def load_model(base_path, adapter_path, vision_tower_path):
    tokenizer = AutoTokenizer.from_pretrained(base_path, use_fast=False, model_max_length=6144)
    config = LlavaQwenConfig.from_pretrained(base_path)
    config.mm_vision_tower = vision_tower_path
    model = LlavaQwenForCausalLM.from_pretrained(
        base_path,
        low_cpu_mem_usage=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        config=config,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model = model.eval().cuda()

    # Greedy generation consumes only logits[:, -1, :].  Transformers 4.40
    # nevertheless projects every prompt position through the full vocabulary
    # on the first decoding step, which can allocate several GiB for long
    # multi-image prompts.  Slice the hidden states at the output head so the
    # computed last-position logits (and therefore decoding) stay identical.
    lm_head = model.get_output_embeddings()
    original_lm_head_forward = lm_head.forward

    def last_position_lm_head_forward(hidden_states):
        if hidden_states.ndim == 3 and hidden_states.shape[1] > 1:
            hidden_states = hidden_states[:, -1:, :]
        return original_lm_head_forward(hidden_states)

    lm_head.forward = last_position_lm_head_forward

    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model()
    vision_tower.to(device="cuda", dtype=torch.bfloat16)
    return tokenizer, model, vision_tower.image_processor


def generate(tokenizer, model, image_processor, image_root, images, user_text, max_new_tokens):
    image_tokens = "\n".join("<image>" for _ in images)
    messages = [{"role": "user", "content": f"{image_tokens}\n{user_text}"}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).cuda()
    expected = int((input_ids == IMAGE_TOKEN_INDEX).sum().item())
    if expected != len(images):
        raise ValueError(f"image-token mismatch: {expected} != {len(images)}")
    tensors = []
    for image_path in images:
        with Image.open(image_root / Path(image_path)) as image:
            pixels = image_processor.preprocess(image.convert("RGB"), return_tensors="pt")["pixel_values"]
        tensors.append(pixels.to(device="cuda", dtype=torch.bfloat16))
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=tensors,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()


def validate_mode_contract(mode, direct_answer, evidence_predictions):
    if direct_answer and mode != "answer":
        raise ValueError("--direct-answer is only valid with --mode answer")
    if direct_answer and evidence_predictions:
        raise ValueError("direct answer must not use --evidence-predictions")
    if mode == "answer" and not direct_answer and not evidence_predictions:
        raise ValueError("evidence-assisted answer mode requires --evidence-predictions")


def build_user_text(row, mode, direct_answer, evidence_predictions, rid):
    if mode == "evidence":
        return f"{row['question']}\n{EVIDENCE_CUE}"
    if direct_answer:
        return row["question"]
    evidence = evidence_predictions[rid]
    return f"{row['question']}\nEvidence:\n{evidence}\n{ANSWER_CUE}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--vision-tower", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--route", choices=("a", "b"), required=True)
    parser.add_argument("--selector-manifest")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--mode", choices=("evidence", "answer"), required=True)
    parser.add_argument(
        "--direct-answer",
        action="store_true",
        help="Answer from frames and question only; valid only with --mode answer.",
    )
    parser.add_argument("--evidence-predictions")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    args = parser.parse_args()

    validate_mode_contract(args.mode, args.direct_answer, args.evidence_predictions)

    rows = load_records(args.annotations)
    if args.start_index < 0 or (args.end_index is not None and args.end_index < args.start_index):
        raise ValueError("invalid start/end indices")
    rows = rows[args.start_index : args.end_index]
    if args.limit:
        rows = rows[: args.limit]
    selector = {}
    if args.route == "b":
        if not args.selector_manifest:
            raise ValueError("route b requires --selector-manifest")
        selector = {item["id"]: item for item in load_records(args.selector_manifest)}
    evidence_predictions = {}
    if args.mode == "answer" and not args.direct_answer:
        if not args.evidence_predictions:
            raise ValueError("evidence-assisted answer mode requires --evidence-predictions")
        evidence_predictions = {item["id"]: item["prediction"] for item in load_records(args.evidence_predictions)}

    output = Path(args.output)
    completed = {item["id"] for item in load_records(output)} if output.exists() else set()
    tokenizer, model, image_processor = load_model(args.base_model, args.adapter, args.vision_tower)
    image_root = Path(args.image_root)
    for row in tqdm(rows):
        rid = row_id(row)
        if rid in completed:
            continue
        if args.route == "a":
            images = row.get("core_frames_paths", row.get("keyframes_path"))
        else:
            images = [item["path"] for item in selector[rid]["selected_frames"]]
        text = build_user_text(row, args.mode, args.direct_answer, evidence_predictions, rid)
        prediction = generate(tokenizer, model, image_processor, image_root, images, text, max_new_tokens=512)
        append_jsonl(
            output,
            {
                "id": rid,
                "video_path": row["video_path"],
                "route": args.route,
                "mode": args.mode,
                "answer_context": (
                    "direct" if args.direct_answer else "evidence_assisted"
                ) if args.mode == "answer" else None,
                "images": images,
                "question": row["question"],
                "prediction": prediction,
                "reference": row["evidence"] if args.mode == "evidence" else row["answer"],
                "options": row.get("options"),
                "correct_answer": row.get("correct_answer"),
            },
        )
        completed.add(rid)


if __name__ == "__main__":
    main()

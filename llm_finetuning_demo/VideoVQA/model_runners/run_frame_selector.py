#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


CAPTION_PROMPT = "<image>\nDescribe the visible scene, people, objects, actions, and state changes concisely and factually."
SELECTOR_PROMPT_VERSION = "videoespresso_reproduction_selector_v4_json_slots_no_time"


def load_records(path):
    with open(path, "r", encoding="utf-8") as handle:
        if str(path).endswith(".json"):
            value = json.load(handle)
            if not isinstance(value, list):
                raise ValueError("JSON annotation must contain a list")
            return value
        return [json.loads(line) for line in handle if line.strip()]


def row_id(row):
    raw = "\0".join((row["video_path"], row["question"], row["answer"]))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def video_id(path):
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:20]


def transform_image(image):
    pipeline = transforms.Compose(
        [
            transforms.Lambda(lambda value: value.convert("RGB")),
            transforms.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return pipeline(image)


def extract_uniform_frames(video_path, output_dir, count):
    from decord import VideoReader, cpu

    reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=2)
    total = len(reader)
    if total <= 0:
        raise ValueError(f"empty video: {video_path}")
    indices = np.linspace(0, total - 1, min(count, total), dtype=int).tolist()
    fps = float(reader.get_avg_fps()) or 1.0
    batch = reader.get_batch(indices).asnumpy()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for slot, (index, pixels) in enumerate(zip(indices, batch)):
        path = output_dir / f"frame_{slot:02d}_idx_{index:08d}.jpg"
        Image.fromarray(pixels).save(path, quality=95)
        records.append({"slot": slot, "frame_index": index, "timestamp": index / fps, "absolute_path": path})
    return records


def caption_frames(model, tokenizer, frames, batch_size):
    generation = {"num_beams": 1, "max_new_tokens": 96, "do_sample": False}
    results = []
    for start in range(0, len(frames), batch_size):
        chunk = frames[start : start + batch_size]
        tensors = []
        for record in chunk:
            with Image.open(record["absolute_path"]) as image:
                tensors.append(transform_image(image))
        pixels = torch.stack(tensors).to(dtype=torch.bfloat16, device="cuda")
        questions = [CAPTION_PROMPT] * len(chunk)
        responses = model.batch_chat(
            tokenizer,
            pixels,
            questions=questions,
            generation_config=dict(generation),
            num_patches_list=[1] * len(chunk),
        )
        for record, response in zip(chunk, responses):
            results.append({**record, "caption": response.strip()})
    return results


def selection_prompt(question, frames):
    caption_lines = "\n".join(
        f"Frame {item['slot']}: caption={item['caption']}" for item in frames
    )
    return (
        "Choose the smallest set of 1 to 4 listed frames that is sufficient to answer the question. "
        "Return JSON only with exactly one field named selected_indices. Its value must be a list of 1 to 4 "
        "distinct integers. Each integer must be the N written after 'Frame N:' below. Never return seconds "
        "or numbers copied from the question. Do not select a frame unless its caption is relevant. "
        f"Valid frame IDs: {[item['slot'] for item in frames]}.\n"
        f"Question: {question}\n{caption_lines}"
    )


def parse_selection(text, valid_indices):
    line = re.search(r"SELECTED\s*:\s*([0-9][0-9, ]*)", text, flags=re.IGNORECASE)
    if line:
        indices = []
        for item in re.findall(r"\d+", line.group(1)):
            index = int(item)
            if index in valid_indices and index not in indices:
                indices.append(index)
        indices.sort()
        if not 1 <= len(indices) <= 4:
            raise ValueError(f"invalid selected indices: {indices}; raw={text!r}")
        return indices, ""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("selector did not return JSON")
    value = json.loads(match.group(0))
    indices = []
    for item in value.get("selected_indices", []):
        index = int(item)
        if index in valid_indices and index not in indices:
            indices.append(index)
    indices.sort()
    if not 1 <= len(indices) <= 4:
        raise ValueError(f"invalid selected indices: {indices}")
    return indices, str(value.get("reason", "")).strip()


def select_frames(model, tokenizer, question, frames):
    prompt = selection_prompt(question, frames)
    messages = [
        {
            "role": "system",
            "content": "You select question-relevant frame IDs. Follow the output schema exactly and output JSON only.",
        },
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    response = tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    indices, reason = parse_selection(response, {item["slot"] for item in frames})
    return indices, reason, response


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--media-root", required=True)
    parser.add_argument("--internvl-model", required=True)
    parser.add_argument("--qwen-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidate-frames", type=int, default=16)
    parser.add_argument("--caption-batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rows = load_records(args.annotations)
    if args.limit:
        rows = rows[: args.limit]
    output = Path(args.output)
    completed = {record["id"] for record in load_records(output)} if output.exists() else set()
    root = Path(args.experiment_root)
    media_root = Path(args.media_root)
    caption_root = root / "route_b" / "selector_cache"
    frames_root = root / "route_b" / "selector_frames"

    intern_tokenizer = AutoTokenizer.from_pretrained(args.internvl_model, trust_remote_code=True, use_fast=False)
    intern_model = AutoModel.from_pretrained(
        args.internvl_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        use_flash_attn=True,
    ).eval().cuda()

    captions_by_video = {}
    for row in rows:
        path = row["video_path"]
        if path in captions_by_video:
            continue
        vid = video_id(path)
        cache_path = caption_root / f"{vid}.json"
        if cache_path.exists():
            captions_by_video[path] = json.loads(cache_path.read_text(encoding="utf-8"))["frames"]
            continue
        frames = extract_uniform_frames(media_root / Path(path), frames_root / vid, args.candidate_frames)
        frames = caption_frames(intern_model, intern_tokenizer, frames, args.caption_batch_size)
        serializable = []
        for item in frames:
            relative = str(PurePosixPath(item["absolute_path"].relative_to(root).as_posix()))
            serializable.append({key: value for key, value in item.items() if key != "absolute_path"} | {"path": relative})
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"video_path": path, "frames": serializable}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        captions_by_video[path] = serializable

    del intern_model
    torch.cuda.empty_cache()
    qwen_tokenizer = AutoTokenizer.from_pretrained(args.qwen_model, use_fast=True)
    qwen_model = AutoModelForCausalLM.from_pretrained(
        args.qwen_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).eval().cuda()

    for row in rows:
        rid = row_id(row)
        if rid in completed:
            continue
        frames = captions_by_video[row["video_path"]]
        indices, reason, raw = select_frames(qwen_model, qwen_tokenizer, row["question"], frames)
        selected = []
        for rank, index in enumerate(indices):
            frame = next(item for item in frames if item["slot"] == index)
            selected.append({**frame, "selection_rank": rank})
        append_jsonl(
            output,
            {
                "id": rid,
                "video_path": row["video_path"],
                "question": row["question"],
                "selector_prompt_version": SELECTOR_PROMPT_VERSION,
                "internvl_model": args.internvl_model,
                "qwen_model": args.qwen_model,
                "candidate_frame_count": len(frames),
                "selected_frames": selected,
                "reason": reason,
                "raw_selector_output": raw,
            },
        )


if __name__ == "__main__":
    main()

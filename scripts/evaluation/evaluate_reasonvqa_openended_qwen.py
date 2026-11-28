from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


DEFAULT_MODEL_PATH = Path("/home/ma-user/work/vlm/Qwen2.5-VL-7B-Instruct")
DEFAULT_VAL_JSONL = Path(
    "/home/ma-user/work/reasoningVQA/managed/40_llamafactory/data/val/"
    "val_2k_seed20260622.jsonl"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/home/ma-user/work/reasoningVQA/managed/50_training_results/eval_openended"
)


@dataclass(frozen=True)
class Score:
    exact: bool
    substring: bool
    semantic_proxy: bool
    property_aware_exact: bool
    property_aware_semantic: bool


NATURESERVE_STATUS_ALIASES = {
    "g1": "critically imperiled",
    "critically imperiled": "critically imperiled",
    "g2": "imperiled",
    "imperiled": "imperiled",
    "g3": "vulnerable",
    "vulnerable": "vulnerable",
    "g4": "apparently secure",
    "apparently secure": "apparently secure",
    "g5": "secure",
    "secure": "secure",
    "gh": "possibly extinct",
    "possibly extinct": "possibly extinct",
    "gx": "presumed extinct",
    "presumed extinct": "presumed extinct",
    "gu": "unrankable",
    "unrankable": "unrankable",
    "gnr": "unranked",
    "unranked": "unranked",
    "not ranked": "unranked",
    "gna": "not applicable",
    "not applicable": "not applicable",
}

IUCN_STATUS_ALIASES = {
    "lc": "least concern",
    "least concern": "least concern",
    "nt": "near threatened",
    "near threatened": "near threatened",
    "vu": "vulnerable",
    "vulnerable": "vulnerable",
    "en": "endangered",
    "endangered": "endangered",
    "endangered status": "endangered",
    "cr": "critically endangered",
    "critically endangered": "critically endangered",
    "ew": "extinct in the wild",
    "extinct in wild": "extinct in the wild",
    "extinct in the wild": "extinct in the wild",
    "ex": "extinct",
    "extinct": "extinct",
    "dd": "data deficient",
    "data deficient": "data deficient",
    "data not available": "data deficient",
    "ne": "not evaluated",
    "not evaluated": "not evaluated",
}

DIEL_CYCLE_ALIASES = {
    "diurnal": "diurnality",
    "diurnality": "diurnality",
    "day active": "diurnality",
    "nocturnal": "nocturnality",
    "nocturnality": "nocturnality",
    "cathemeral": "cathemeral",
}

STRUCTURED_PROPERTY_IDS = {"P141", "P3648", "P9566"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2.5-VL open-ended ReasonVQA answers on raw JSONL rows."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--vqa-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-visual-tokens", type=int, default=256)
    parser.add_argument("--max-visual-tokens", type=int, default=768)
    parser.add_argument("--device", choices=("auto", "npu", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--torch-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument(
        "--model-class",
        choices=(
            "auto",
            "qwen2_5_vl",
            "auto_image_text_to_text",
            "auto_vision2seq",
            "auto_causal_lm",
        ),
        default="auto",
    )
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def correct_answer_index(row: dict[str, Any]) -> int | None:
    if isinstance(row.get("correct_index"), int):
        return int(row["correct_index"])
    correct = row.get("correct") or []
    if sum(1 for value in correct if value == 1) == 1:
        return correct.index(1)
    return None


def correct_answer(row: dict[str, Any]) -> str:
    explicit = row.get("correct_answer")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    answers = row.get("answers") or []
    index = correct_answer_index(row)
    if index is None or index >= len(answers):
        raise ValueError(f"Row has no unique answer: qid={row.get('question_id')}")
    return str(answers[index]).strip()


def normalize_text(value: Any) -> str:
    value = str(value or "").casefold().strip()
    value = value.replace("osnabrück", "osnabruck")
    value = re.sub(r"[\(\)\[\]\{\}\"'`]", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    value = re.sub(r"\b(the|a|an)\b", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def contains_answer(prediction: str, answer: str) -> bool:
    prediction_norm = f" {normalize_text(prediction)} "
    answer_norm = normalize_text(answer)
    return bool(answer_norm and f" {answer_norm} " in prediction_norm)


def fuzzy_answer_match(prediction: str, answer: str) -> bool:
    prediction_norm = normalize_text(prediction)
    answer_norm = normalize_text(answer)
    if not prediction_norm or not answer_norm:
        return False
    if prediction_norm == answer_norm:
        return True
    if contains_answer(prediction, answer):
        return True
    return SequenceMatcher(None, prediction_norm, answer_norm).ratio() >= 0.86


def canonical_property_answer(value: Any, property_id: str | None) -> str:
    normalized = normalize_text(value)
    if property_id == "P3648":
        return NATURESERVE_STATUS_ALIASES.get(normalized, normalized)
    if property_id == "P141":
        return IUCN_STATUS_ALIASES.get(normalized, normalized)
    if property_id == "P9566":
        return DIEL_CYCLE_ALIASES.get(normalized, normalized)
    return normalized


def property_aware_semantic_match(
    prediction: str,
    answer: str,
    property_id: str | None,
) -> bool:
    prediction_norm = canonical_property_answer(prediction, property_id)
    answer_norm = canonical_property_answer(answer, property_id)
    if not prediction_norm or not answer_norm:
        return False
    if prediction_norm == answer_norm:
        return True
    if property_id in STRUCTURED_PROPERTY_IDS:
        return False
    return fuzzy_answer_match(prediction, answer)


def score_open_prediction(
    prediction: str,
    answer: str,
    property_id: str | None = None,
) -> Score:
    exact = normalize_text(prediction) == normalize_text(answer)
    substring = contains_answer(prediction, answer)
    semantic_proxy = substring or fuzzy_answer_match(prediction, answer)
    property_aware_exact = (
        canonical_property_answer(prediction, property_id)
        == canonical_property_answer(answer, property_id)
    )
    return Score(
        exact=exact,
        substring=substring,
        semantic_proxy=semantic_proxy,
        property_aware_exact=property_aware_exact,
        property_aware_semantic=property_aware_semantic_match(
            prediction,
            answer,
            property_id,
        ),
    )


def extract_final_answer_text(prediction: str) -> str:
    text = str(prediction or "").strip()
    if not text:
        return ""
    answer_matches = re.findall(
        r"<answer>\s*(.*?)\s*</answer>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if answer_matches:
        return answer_matches[-1].strip()
    final_matches = re.findall(
        r"(?:final\s+answer|answer)\s*[:：]\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if final_matches:
        return final_matches[-1].strip()
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<reasoning>.*?</reasoning>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    return text.strip()


def build_prompt(row: dict[str, Any]) -> str:
    return (
        "Answer the visual question using the image and any required factual "
        "knowledge. Give only the short answer, with no explanation.\n"
        f"Question: {row['question']}"
    )


def load_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_done(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    done: dict[int, dict[str, Any]] = {}
    for row in read_jsonl(path):
        done[int(row["question_id"])] = row
    return done


def iter_batches(items: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def choose_device(kind: str) -> str:
    if kind == "cpu":
        return "cpu"
    if kind in {"auto", "npu"}:
        try:
            import torch  # noqa: F401
            import torch_npu  # noqa: F401

            if torch.npu.is_available():
                return "npu:0"
        except Exception:
            if kind == "npu":
                raise
    if kind in {"auto", "cuda"}:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    if kind in {"npu", "cuda"}:
        raise RuntimeError(f"Requested device {kind!r} is unavailable")
    return "cpu"


def resolve_torch_dtype(dtype_name: str, device: str) -> Any:
    import torch

    if dtype_name == "float16" or (dtype_name == "auto" and device.startswith("npu")):
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    return "auto"


def move_inputs_to_device(inputs: Any, device: str) -> Any:
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


def generate_batch(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    device: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    import torch
    from PIL import Image

    texts = []
    images = []
    for row in rows:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": build_prompt(row)},
                ],
            }
        ]
        texts.append(
            processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        images.append(Image.open(row["image_path"]).convert("RGB"))

    try:
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
    finally:
        for image in images:
            image.close()

    inputs = move_inputs_to_device(inputs, device)
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )

    trimmed_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    predictions = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    results = []
    for row, prediction in zip(rows, predictions):
        answer = correct_answer(row)
        property_id = row.get("property_id")
        scored_prediction = extract_final_answer_text(prediction)
        score = score_open_prediction(scored_prediction, answer, property_id=property_id)
        results.append(
            {
                "question_id": row["question_id"],
                "image_id": row.get("image_id"),
                "image_path": row.get("image_path"),
                "question": row.get("question"),
                "property_id": property_id,
                "property_label": row.get("property_label"),
                "property_group": row.get("property_group"),
                "gold_answer": answer,
                "raw_prediction": prediction.strip(),
                "scored_prediction": scored_prediction,
                "exact": int(score.exact),
                "substring": int(score.substring),
                "semantic_proxy": int(score.semantic_proxy),
                "property_aware_exact": int(score.property_aware_exact),
                "property_aware_semantic": int(score.property_aware_semantic),
            }
        )
    return results


def accuracy(rows: list[dict[str, Any]], key: str) -> float:
    return float(sum(int(row[key]) for row in rows) / len(rows)) if rows else math.nan


def ensure_prediction_scores(row: dict[str, Any]) -> dict[str, Any]:
    if "property_aware_exact" in row and "property_aware_semantic" in row:
        return row
    answer = str(row.get("gold_answer") or "")
    prediction = str(row.get("scored_prediction") or row.get("raw_prediction") or "")
    score = score_open_prediction(prediction, answer, property_id=row.get("property_id"))
    updated = dict(row)
    updated.setdefault("exact", int(score.exact))
    updated.setdefault("substring", int(score.substring))
    updated.setdefault("semantic_proxy", int(score.semantic_proxy))
    updated["property_aware_exact"] = int(score.property_aware_exact)
    updated["property_aware_semantic"] = int(score.property_aware_semantic)
    return updated


def summarize(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    scored_predictions = [ensure_prediction_scores(row) for row in predictions]
    return {
        "n": len(scored_predictions),
        "exact_acc": accuracy(scored_predictions, "exact"),
        "substring_acc": accuracy(scored_predictions, "substring"),
        "semantic_proxy_acc": accuracy(scored_predictions, "semantic_proxy"),
        "property_aware_exact_acc": accuracy(scored_predictions, "property_aware_exact"),
        "property_aware_semantic_acc": accuracy(scored_predictions, "property_aware_semantic"),
    }


def write_report(output_dir: Path, metrics: dict[str, Any], run_config: dict[str, Any]) -> None:
    lines = [
        "# ReasonVQA Open-Ended Evaluation",
        "",
        f"- Model: `{run_config['model']}`",
        f"- Adapter: `{run_config.get('adapter') or '-'}`",
        f"- VQA JSONL: `{run_config['vqa_jsonl']}`",
        f"- Samples: {metrics['n']}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Exact | {metrics['exact_acc']:.4f} |",
        f"| Substring | {metrics['substring_acc']:.4f} |",
        f"| Semantic proxy | {metrics['semantic_proxy_acc']:.4f} |",
        f"| Property-aware exact | {metrics['property_aware_exact_acc']:.4f} |",
        f"| Property-aware semantic | {metrics['property_aware_semantic_acc']:.4f} |",
    ]
    (output_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_generation_class(args: argparse.Namespace) -> Any:
    import transformers

    if args.model_class == "qwen2_5_vl":
        return transformers.Qwen2_5_VLForConditionalGeneration

    if args.model_class == "auto":
        try:
            config = transformers.AutoConfig.from_pretrained(
                args.model,
                trust_remote_code=True,
                local_files_only=args.local_files_only,
            )
            if getattr(config, "model_type", "") == "qwen2_5_vl":
                return transformers.Qwen2_5_VLForConditionalGeneration
        except Exception:
            pass
        candidates = (
            "Qwen3VLForConditionalGeneration",
            "Qwen3_VLForConditionalGeneration",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        )
    elif args.model_class == "auto_image_text_to_text":
        candidates = ("AutoModelForImageTextToText",)
    elif args.model_class == "auto_vision2seq":
        candidates = ("AutoModelForVision2Seq",)
    elif args.model_class == "auto_causal_lm":
        candidates = ("AutoModelForCausalLM",)
    else:
        raise ValueError(f"Unsupported model_class: {args.model_class}")

    for name in candidates:
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise RuntimeError(f"No usable model class found for model_class={args.model_class}")


def load_model_and_processor(args: argparse.Namespace, device: str) -> tuple[Any, Any]:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        min_pixels=args.min_visual_tokens * 28 * 28,
        max_pixels=args.max_visual_tokens * 28 * 28,
    )
    processor.tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {
        "torch_dtype": resolve_torch_dtype(args.torch_dtype, device),
        "trust_remote_code": True,
        "local_files_only": args.local_files_only,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    model_cls = load_generation_class(args)
    model = model_cls.from_pretrained(args.model, **model_kwargs)
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device)
    model.eval()
    return model, processor


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_tag = "adapter" if args.adapter else "baseline"
    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / f"{model_tag}_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"

    rows = load_rows(args.vqa_jsonl, args.limit)
    done = load_done(prediction_path) if args.resume else {}
    work_items = [row for row in rows if int(row["question_id"]) not in done]

    device = choose_device(args.device)
    model, processor = load_model_and_processor(args, device)

    predictions = list(done.values())
    total = len(predictions) + len(work_items)
    started = time.time()
    for batch_index, batch in enumerate(iter_batches(work_items, args.batch_size), start=1):
        batch_results = generate_batch(
            model=model,
            processor=processor,
            rows=batch,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )
        predictions.extend(batch_results)
        append_jsonl(prediction_path, batch_results)
        if len(predictions) % args.progress_every == 0 or len(predictions) >= total:
            print(
                json.dumps(
                    {
                        "completed": len(predictions),
                        "total": total,
                        "batch": batch_index,
                        "elapsed_sec": round(time.time() - started, 1),
                        "last_question_id": batch_results[-1]["question_id"],
                        "last_prediction": batch_results[-1]["raw_prediction"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    predictions = [
        ensure_prediction_scores(row)
        for row in sorted(predictions, key=lambda row: int(row["question_id"]))
    ]
    write_jsonl(prediction_path, predictions)
    metrics = summarize(predictions)
    run_config = {
        "model": str(args.model),
        "adapter": str(args.adapter) if args.adapter else None,
        "vqa_jsonl": str(args.vqa_jsonl),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "min_visual_tokens": args.min_visual_tokens,
        "max_visual_tokens": args.max_visual_tokens,
        "device": device,
        "torch_dtype": args.torch_dtype,
        "model_class": args.model_class,
        "limit": args.limit,
    }
    metrics_path.write_text(
        json.dumps({"metrics": metrics, "run_config": run_config}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(output_dir, metrics, run_config)
    print(json.dumps({"output_dir": str(output_dir), "metrics": metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()

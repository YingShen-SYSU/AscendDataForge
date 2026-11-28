from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from videoespresso_ds_semantic_common import (
    DEFAULT_CONFIG_PATH,
    JUDGE_SYSTEM_PROMPT,
    ChatClient,
    build_judge_user_prompt,
    is_strict_json_object,
    load_api_config,
    parse_json_payload,
    validate_scores,
)


LLAMA_MODEL = "/data/llm_models/DeepSeek-R1-Distill-Llama-8B"
QWEN_MODEL = "/data/llm_models/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_OUTPUT_DIR = Path("outputs/videoespresso_20260713_json_smoke")


@dataclass(frozen=True)
class SmokeConfig:
    stage: str
    model_path: str
    output_dir: Path
    attempt_count: int = 30
    seed: int = 20260713
    generation_settings: dict[str, Any] = field(
        default_factory=lambda: {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": 1100,
        }
    )

    def __post_init__(self) -> None:
        if self.stage not in {"llama_baseline", "llama_hardened", "qwen_baseline", "api"}:
            raise ValueError(f"Unsupported smoke stage: {self.stage!r}")
        if self.attempt_count != 30:
            raise ValueError("Strict JSON stability requires exactly 30 attempts")
        if self.generation_settings.get("do_sample") is not False:
            raise ValueError("Strict JSON smoke must use deterministic greedy decoding")
        if float(self.generation_settings.get("temperature", 0.0)) != 0.0:
            raise ValueError("Strict JSON smoke temperature must be 0.0")
        if int(self.generation_settings.get("max_new_tokens", 0)) <= 0:
            raise ValueError("max_new_tokens must be positive")


SMOKE_CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "role_continuity",
        "question": "What roles does the rabbit perform across the two scenes?",
        "prediction": "The rabbit works as a technician in the workshop and later presents the product on stage.",
        "expected_id": "C0",
        "candidates": [
            {"candidate_id": "C0", "text": "The rabbit works as a technician in the workshop and later presents the product on stage."},
            {"candidate_id": "C1", "text": "The rabbit is only a customer and never works as a technician."},
            {"candidate_id": "C2", "text": "The rabbit leaves the workshop before another person presents the product."},
            {"candidate_id": "C3", "text": "The rabbit repairs the stage while a technician presents the product."},
        ],
    },
    {
        "case_id": "temporal_order",
        "question": "What happens after the woman opens the door?",
        "prediction": "After opening the door, she carries the box into the room.",
        "expected_id": "C2",
        "candidates": [
            {"candidate_id": "C0", "text": "She carries the box away before opening the door."},
            {"candidate_id": "C1", "text": "She closes the door and leaves the box outside."},
            {"candidate_id": "C2", "text": "She takes the box into the room after opening the door."},
            {"candidate_id": "C3", "text": "Another person opens the door while she drops the box."},
        ],
    },
    {
        "case_id": "causal_contrast",
        "question": "Why does the driver stop the car?",
        "prediction": "The driver stops because a pedestrian steps into the crosswalk.",
        "expected_id": "C1",
        "candidates": [
            {"candidate_id": "C0", "text": "The driver stops because the road becomes empty."},
            {"candidate_id": "C1", "text": "A pedestrian entering the crosswalk causes the driver to stop."},
            {"candidate_id": "C2", "text": "The pedestrian stops because the car accelerates through the crossing."},
            {"candidate_id": "C3", "text": "The driver parks before any pedestrian reaches the road."},
        ],
    },
)


def _stable(result: dict[str, Any]) -> bool:
    return (
        result.get("attempt_count") == 30
        and result.get("raw_json_rate") == 1.0
        and result.get("parse_rate") == 1.0
        and result.get("schema_rate") == 1.0
    )


def select_next_backend(results: dict[str, dict[str, Any]]) -> dict[str, str]:
    baseline = results.get("llama_baseline")
    if baseline is None:
        return {"stage": "llama_baseline", "backend": "DeepSeek-R1-Distill-Llama-8B", "reason": "initial local compliance gate"}
    if _stable(baseline):
        if baseline.get("semantic_sanity_ok") is True:
            return {"stage": "complete", "backend": "DeepSeek-R1-Distill-Llama-8B", "reason": "baseline JSON and semantic gates passed"}
        return {"stage": "api", "backend": "deepseek-v4-flash", "reason": "Llama JSON passed but semantic sanity failed"}

    hardened = results.get("llama_hardened")
    if hardened is None:
        return {"stage": "llama_hardened", "backend": "DeepSeek-R1-Distill-Llama-8B", "reason": "baseline JSON compliance was unstable"}
    if _stable(hardened):
        if hardened.get("semantic_sanity_ok") is True:
            return {"stage": "complete", "backend": "DeepSeek-R1-Distill-Llama-8B", "reason": "hardened JSON and semantic gates passed"}
        return {"stage": "api", "backend": "deepseek-v4-flash", "reason": "hardened Llama semantics failed"}

    qwen = results.get("qwen_baseline")
    if qwen is None:
        return {"stage": "qwen_baseline", "backend": "DeepSeek-R1-Distill-Qwen-7B", "reason": "hardened Llama JSON compliance remained unstable"}
    if _stable(qwen) and qwen.get("semantic_sanity_ok") is True:
        return {"stage": "complete", "backend": "DeepSeek-R1-Distill-Qwen-7B", "reason": "Qwen JSON and semantic gates passed"}
    return {"stage": "api", "backend": "deepseek-v4-flash", "reason": "local fallback did not pass all gates"}


def _rate(attempts: list[dict[str, Any]], key: str) -> float:
    return sum(bool(item.get(key)) for item in attempts) / len(attempts)


def summarize_smoke_attempts(
    *,
    config: SmokeConfig,
    attempts: list[dict[str, Any]],
    prompt: str,
    command: str,
) -> dict[str, Any]:
    if len(attempts) != config.attempt_count:
        raise ValueError(f"Expected {config.attempt_count} attempts, got {len(attempts)}")
    summary = {
        "schema_version": "videoespresso_semantic_json_smoke_v1",
        "stage": config.stage,
        "model_path": config.model_path,
        "attempt_count": config.attempt_count,
        "seed": config.seed,
        "generation_settings": config.generation_settings,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "command": command,
        "raw_json_rate": _rate(attempts, "raw_json_ok"),
        "parse_rate": _rate(attempts, "parse_ok"),
        "schema_rate": _rate(attempts, "schema_ok"),
        "semantic_sanity_rate": _rate(attempts, "semantic_ok"),
        "semantic_sanity_ok": all(bool(item.get("semantic_ok")) for item in attempts),
        "mean_latency_ms": sum(float(item.get("latency_ms", 0.0)) for item in attempts) / len(attempts),
        "max_latency_ms": max(float(item.get("latency_ms", 0.0)) for item in attempts),
    }
    summary["stable"] = _stable(summary)
    if config.stage == "llama_baseline":
        decision_inputs = {"llama_baseline": summary}
        summary["selected_next"] = select_next_backend(decision_inputs)
    elif config.stage == "llama_hardened":
        decision_inputs = {
            "llama_baseline": {"attempt_count": 30, "raw_json_rate": 0.0},
            "llama_hardened": summary,
        }
        summary["selected_next"] = select_next_backend(decision_inputs)
    elif config.stage == "qwen_baseline":
        decision_inputs = {
            "llama_baseline": {"attempt_count": 30, "raw_json_rate": 0.0},
            "llama_hardened": {"attempt_count": 30, "raw_json_rate": 0.0},
            "qwen_baseline": summary,
        }
        summary["selected_next"] = select_next_backend(decision_inputs)
    else:
        summary["selected_next"] = {
            "stage": "complete" if summary["stable"] and summary["semantic_sanity_ok"] else "api_failed",
            "backend": "deepseek-v4-flash",
            "reason": "API smoke passed all gates" if summary["stable"] and summary["semantic_sanity_ok"] else "API smoke failed one or more gates",
        }
    return summary


def write_smoke_artifacts(
    *,
    config: SmokeConfig,
    attempts: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = config.output_dir / f"{config.stage}_attempts.jsonl"
    summary_path = config.output_dir / f"{config.stage}_summary.json"
    attempts_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in attempts),
        encoding="utf-8",
        newline="\n",
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _prompt_for_case(case: dict[str, Any], *, hardened: bool) -> str:
    contract = build_judge_user_prompt(
        str(case["question"]),
        str(case["prediction"]),
        list(case["candidates"]),
    )
    rules = (
        "Return exactly one RFC 8259 JSON object. The first output character must be { and the last must be }. "
        "Do not emit analysis, <think> tags, Markdown fences, commentary, or additional keys. "
        "Use all and only the requested candidate IDs; similarity must be a finite number from 0 to 100 and reason must be a concise string."
    )
    if hardened:
        rules += " Begin the JSON object immediately; generation has already been prefixed with its opening brace."
    return f"{JUDGE_SYSTEM_PROMPT}\n\nSTRICT OUTPUT RULES:\n{rules}\n\n{contract}"


def build_api_prompt_contract(*, model: str, max_tokens: int) -> str:
    contract = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "messages_by_case": [
            {
                "case_id": case["case_id"],
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_judge_user_prompt(
                            str(case["question"]),
                            str(case["prediction"]),
                            list(case["candidates"]),
                        ),
                    },
                ],
            }
            for case in SMOKE_CASES
        ],
    }
    return json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _balanced_root_complete(text: str) -> bool:
    if not text.startswith("{"):
        return False
    depth = 0
    in_string = False
    escaped = False
    for index, character in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return not text[index + 1 :].strip()
            if depth < 0:
                return False
    return False


def _passes_semantic_sanity(scores: dict[str, dict[str, Any]], expected_id: str) -> bool:
    expected_score = float(scores[expected_id]["similarity"])
    other_scores = [
        float(score["similarity"])
        for candidate_id, score in scores.items()
        if candidate_id != expected_id
    ]
    return expected_score >= 80.0 and expected_score >= max(other_scores)


def run_local_smoke(config: SmokeConfig) -> tuple[list[dict[str, Any]], str]:
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, StoppingCriteria, StoppingCriteriaList

    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    tokenizer_config = json.loads(
        (Path(config.model_path) / "tokenizer_config.json").read_text(encoding="utf-8")
    )

    def token_text(value: Any) -> str:
        return str(value["content"] if isinstance(value, dict) else value)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(config.model_path) / "tokenizer.json"),
        bos_token=token_text(tokenizer_config["bos_token"]),
        eos_token=token_text(tokenizer_config["eos_token"]),
        pad_token=token_text(tokenizer_config["pad_token"]),
        chat_template=tokenizer_config["chat_template"],
        model_max_length=int(tokenizer_config["model_max_length"]),
    )
    model.eval()
    hardened = config.stage == "llama_hardened"
    prompts = [_prompt_for_case(case, hardened=hardened) for case in SMOKE_CASES]
    prompt_contract = "\n\n---CASE---\n\n".join(prompts)
    attempts: list[dict[str, Any]] = []

    class BalancedJsonStop(StoppingCriteria):
        def __init__(self, start_length: int):
            self.start_length = start_length

        def __call__(self, input_ids, scores, **kwargs):
            generated = tokenizer.decode(input_ids[0, self.start_length :], skip_special_tokens=True)
            return _balanced_root_complete("{" + generated)

    for attempt_number in range(1, config.attempt_count + 1):
        case = SMOKE_CASES[(attempt_number - 1) % len(SMOKE_CASES)]
        prompt = prompts[(attempt_number - 1) % len(prompts)]
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if hardened:
            rendered += "{"
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        start_length = int(inputs["input_ids"].shape[-1])
        stopping = StoppingCriteriaList([BalancedJsonStop(start_length)]) if hardened else None
        generation_args = {
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "max_new_tokens": int(config.generation_settings["max_new_tokens"]),
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, **generation_args, stopping_criteria=stopping)
        latency_ms = (time.perf_counter() - started) * 1000.0
        generated_ids = output[0, start_length:]
        raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if hardened:
            raw_text = "{" + raw_text
        raw_text = raw_text.strip()
        parse_ok = False
        schema_ok = False
        semantic_ok = False
        error: str | None = None
        try:
            payload = parse_json_payload(raw_text)
            parse_ok = True
            scores = validate_scores(payload, [item["candidate_id"] for item in case["candidates"]])
            schema_ok = True
            semantic_ok = _passes_semantic_sanity(scores, str(case["expected_id"]))
        except Exception as exc:  # noqa: BLE001 - smoke records the exact failure class
            error = f"{type(exc).__name__}: {exc}"
        finish_reason = "balanced_json" if hardened and _balanced_root_complete(raw_text) else "eos_or_limit"
        row = {
            "attempt": attempt_number,
            "case_id": case["case_id"],
            "raw_text": raw_text,
            "raw_json_ok": is_strict_json_object(raw_text),
            "parse_ok": parse_ok,
            "schema_ok": schema_ok,
            "semantic_ok": semantic_ok,
            "latency_ms": round(latency_ms, 3),
            "finish_reason": finish_reason,
            "error": error,
        }
        attempts.append(row)
        print(json.dumps({key: row[key] for key in ("attempt", "case_id", "raw_json_ok", "parse_ok", "schema_ok", "semantic_ok", "latency_ms")}, ensure_ascii=False), flush=True)
    del model
    torch.cuda.empty_cache()
    return attempts, prompt_contract


def run_api_smoke(config: SmokeConfig, config_path: str) -> tuple[list[dict[str, Any]], str]:
    api_config = load_api_config(config_path)
    client = ChatClient(api_config)
    max_tokens = int(config.generation_settings["max_new_tokens"])
    prompt_contract = build_api_prompt_contract(model=api_config.model, max_tokens=max_tokens)
    attempts: list[dict[str, Any]] = []
    for attempt_number in range(1, config.attempt_count + 1):
        case = SMOKE_CASES[(attempt_number - 1) % len(SMOKE_CASES)]
        user_prompt = build_judge_user_prompt(
            str(case["question"]),
            str(case["prediction"]),
            list(case["candidates"]),
        )
        started = time.perf_counter()
        parse_ok = False
        schema_ok = False
        semantic_ok = False
        error: str | None = None
        raw_text = ""
        canonical_json: str | None = None
        finish_reason: str | None = None
        try:
            raw_text, api_meta = client.chat_raw(
                system=JUDGE_SYSTEM_PROMPT,
                user=user_prompt,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            finish_reason = str(api_meta.get("finish_reason") or "")
            payload = parse_json_payload(raw_text)
            parse_ok = True
            canonical_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            scores = validate_scores(payload, [item["candidate_id"] for item in case["candidates"]])
            schema_ok = True
            semantic_ok = _passes_semantic_sanity(scores, str(case["expected_id"]))
        except Exception as exc:  # noqa: BLE001 - smoke records API failures per attempt
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - started) * 1000.0
        row = {
            "attempt": attempt_number,
            "case_id": case["case_id"],
            "raw_text": raw_text,
            "raw_text_source": "api_message_content",
            "canonical_json": canonical_json,
            "raw_json_ok": bool(raw_text) and is_strict_json_object(raw_text),
            "parse_ok": parse_ok,
            "schema_ok": schema_ok,
            "semantic_ok": semantic_ok,
            "latency_ms": round(latency_ms, 3),
            "finish_reason": finish_reason,
            "error": error,
        }
        attempts.append(row)
        print(json.dumps({key: row[key] for key in ("attempt", "case_id", "raw_json_ok", "parse_ok", "schema_ok", "semantic_ok", "latency_ms")}, ensure_ascii=False), flush=True)
    return attempts, prompt_contract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("llama_baseline", "llama_hardened", "qwen_baseline", "api"), required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--attempt-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--max-new-tokens", type=int, default=1100)
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
    if args.stage == "qwen_baseline":
        default_model = QWEN_MODEL
    elif args.stage == "api":
        default_model = "deepseek-v4-flash"
    else:
        default_model = LLAMA_MODEL
    config = SmokeConfig(
        stage=args.stage,
        model_path=args.model_path or default_model,
        output_dir=args.output_dir,
        attempt_count=args.attempt_count,
        seed=args.seed,
        generation_settings={"do_sample": False, "temperature": 0.0, "max_new_tokens": args.max_new_tokens},
    )
    attempts_path = config.output_dir / f"{config.stage}_attempts.jsonl"
    summary_path = config.output_dir / f"{config.stage}_summary.json"
    if not args.overwrite and (attempts_path.exists() or summary_path.exists()):
        raise FileExistsError("Refusing to overwrite existing smoke artifacts; pass --overwrite")
    if config.stage == "api":
        attempts, prompt = run_api_smoke(config, args.config)
    else:
        attempts, prompt = run_local_smoke(config)
    command = " ".join(shlex.quote(item) for item in sys.argv)
    summary = summarize_smoke_attempts(config=config, attempts=attempts, prompt=prompt, command=command)
    write_smoke_artifacts(config=config, attempts=attempts, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["stable"] and summary["semantic_sanity_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

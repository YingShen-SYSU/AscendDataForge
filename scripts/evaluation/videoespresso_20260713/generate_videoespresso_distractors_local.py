#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from videoespresso_ds_semantic_common import (
    DISTRACTOR_CANDIDATE_SYSTEM_PROMPT,
    DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT,
    PROTOCOL_VERSION,
    build_distractor_candidate_user_prompt,
    build_distractor_standardization_user_prompt,
    parse_json_payload,
    read_json,
    read_jsonl,
    sha256_file,
    token_count,
    validate_distractor_candidates,
    validate_standardized_options,
    write_json,
)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def normalize_local_stage_a_payload(payload: dict[str, Any]) -> dict[str, Any]:
    items = payload.get("distractors")
    if not isinstance(items, list):
        return payload
    return {
        "distractors": [
            {
                "text": item.get("text"),
                "decisive_factual_error": item.get("decisive_factual_error"),
            }
            if isinstance(item, dict)
            else item
            for item in items
        ]
    }


def normalize_local_stage_b_payload(payload: dict[str, Any]) -> dict[str, Any]:
    items = payload.get("standardized_distractors")
    if not isinstance(items, list):
        return payload
    return {
        "standardized_reference": payload.get("standardized_reference"),
        "standardized_distractors": [
            {"text": item.get("text")} if isinstance(item, dict) else item
            for item in items
        ],
    }


def generate_text(
    model: Any,
    tokenizer: Any,
    *,
    system: str,
    user: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    terminators = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in terminators:
        terminators.append(eot_id)
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            eos_token_id=terminators,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0, encoded["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()


def generate_one(
    model: Any,
    tokenizer: Any,
    row: dict[str, Any],
    *,
    model_name: str,
    manifest_sha: str,
    retries: int,
) -> dict[str, Any]:
    stage_a_error: str | None = None
    candidates: list[dict[str, str]] | None = None
    stage_a_raw = ""
    for _ in range(retries):
        prompt = build_distractor_candidate_user_prompt(row, stage_a_error)
        stage_a_raw = generate_text(
            model,
            tokenizer,
            system=DISTRACTOR_CANDIDATE_SYSTEM_PROMPT,
            user=prompt,
            max_new_tokens=1100,
            temperature=0.3,
        )
        try:
            candidates = validate_distractor_candidates(
                normalize_local_stage_a_payload(parse_json_payload(stage_a_raw)),
                str(row["answer"]),
            )
            break
        except Exception as exc:
            stage_a_error = f"{type(exc).__name__}: {exc}"
    if candidates is None:
        raise RuntimeError(f"Local Stage A failed for {row['id']}: {stage_a_error}")

    stage_b_error: str | None = None
    standardized: dict[str, Any] | None = None
    stage_b_raw = ""
    for _ in range(retries):
        prompt = build_distractor_standardization_user_prompt(
            row, candidates, stage_b_error
        )
        stage_b_raw = generate_text(
            model,
            tokenizer,
            system=DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT,
            user=prompt,
            max_new_tokens=1400,
            temperature=0.0,
        )
        try:
            standardized = validate_standardized_options(
                normalize_local_stage_b_payload(parse_json_payload(stage_b_raw)),
                str(row["answer"]),
                candidates,
            )
            break
        except Exception as exc:
            stage_b_error = f"{type(exc).__name__}: {exc}"
    if standardized is None:
        raise RuntimeError(f"Local Stage B failed for {row['id']}: {stage_b_error}")

    standardized_reference = str(standardized["standardized_reference"])
    distractors = [
        {**item, "token_count": token_count(item["text"])}
        for item in standardized["distractors"]
    ]
    return {
        "schema_version": "videoespresso_local_distractor_v1",
        "protocol_version": PROTOCOL_VERSION,
        "id": row["id"],
        "sample_id": row.get("sample_id"),
        "qa_id": row.get("qa_id"),
        "source": row.get("source"),
        "task": row.get("task"),
        "reasoning_axis": row.get("reasoning_axis"),
        "question": row["question"],
        "original_reference": row["answer"],
        "reference_answer": row["answer"],
        "standardized_reference": standardized_reference,
        "reference_token_count": token_count(str(row["answer"])),
        "standardized_reference_token_count": token_count(standardized_reference),
        "stage_a_candidates": candidates,
        "distractors": distractors,
        "model": model_name,
        "manifest_sha256": manifest_sha,
        "generation_stages": {
            "candidate_generation": {
                "raw_response_sha256": hashlib.sha256(stage_a_raw.encode()).hexdigest(),
                "validation_status": "passed",
            },
            "joint_standardization": {
                "raw_response_sha256": hashlib.sha256(stage_b_raw.encode()).hexdigest(),
                "validation_status": "passed",
            },
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze-summary", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    rows = read_jsonl(args.manifest)
    if len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} manifest rows, got {len(rows)}")
    manifest_sha = sha256_file(args.manifest)
    freeze = read_json(args.freeze_summary)
    expected_sha = ((freeze.get("artifacts") or {}).get("answer_eval") or {}).get("sha256")
    if freeze.get("quality_gate_pass") is not True or expected_sha != manifest_sha:
        raise ValueError("Frozen manifest contract failed")
    selected = rows[args.start_index :]
    if args.max_rows is not None:
        selected = selected[: args.max_rows]
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        completed = {str(row["id"]): row for row in read_jsonl(args.output)}
    elif args.output.exists():
        raise FileExistsError(args.output)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="flash_attention_2",
    ).eval()
    failures: dict[str, str] = {}
    for index, row in enumerate(selected, start=1):
        row_id = str(row["id"])
        if row_id in completed:
            continue
        try:
            result = generate_one(
                model,
                tokenizer,
                row,
                model_name=args.model_name,
                manifest_sha=manifest_sha,
                retries=args.retries,
            )
        except Exception as exc:
            failures[row_id] = str(exc)
            print(
                json.dumps(
                    {"failed": len(failures), "total": len(selected), "id": row_id},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            continue
        append_jsonl(args.output, result)
        completed[row_id] = result
        print(json.dumps({"completed": len(completed), "total": len(selected), "id": row_id}), flush=True)

    ordered = [
        completed[str(row["id"])]
        for row in selected
        if str(row["id"]) in completed
    ]
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered),
        encoding="utf-8",
    )
    output_sha = sha256_file(args.output)
    write_json(
        args.summary,
        {
            "schema_version": "videoespresso_local_distractor_summary_v1",
            "success": not failures and len(ordered) == len(selected),
            "manifest_sha256": manifest_sha,
            "output": str(args.output.resolve()),
            "output_sha256": output_sha,
            "output_rows": len(ordered),
            "unique_ids": len(ordered),
            "distractor_count": sum(len(row["distractors"]) for row in ordered),
            "failure_count": len(failures),
            "model": args.model_name,
            "runtime_sec": time.perf_counter() - started,
            "errors": [
                {"id": row_id, "error": message}
                for row_id, message in sorted(failures.items())
            ],
        },
    )
    return 0 if not failures and len(ordered) == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())

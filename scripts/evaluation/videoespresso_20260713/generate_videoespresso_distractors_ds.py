from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from videoespresso_ds_semantic_common import (
    DEFAULT_CONFIG_PATH,
    DISTRACTOR_CANDIDATE_SYSTEM_PROMPT,
    DISTRACTOR_CANDIDATE_USER_TEMPLATE,
    DISTRACTOR_REPAIR_SYSTEM_PROMPT,
    DISTRACTOR_REPAIR_USER_TEMPLATE,
    DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT,
    DISTRACTOR_STANDARDIZATION_USER_TEMPLATE,
    MODEL_NAME,
    PROTOCOL_VERSION,
    ChatClient,
    append_jsonl,
    build_distractor_candidate_user_prompt,
    build_distractor_repair_user_prompt,
    build_distractor_standardization_user_prompt,
    call_with_retries,
    canonical_json_bytes,
    collect_individually_valid_distractor_candidates,
    load_api_config,
    normalize_text,
    parse_json_payload,
    prompt_bundle_sha256,
    prompt_sha256,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    stage_b_length_balance_contract,
    token_count,
    validate_distractor_candidates,
    validate_standardized_options,
    write_json,
)


PROVENANCE_PATH = Path(__file__).with_name("distractor_prompt_provenance.json")
COMMON_PATH = Path(__file__).with_name("videoespresso_ds_semantic_common.py")
STAGE_A_TEMPERATURE = 0.2
STAGE_A_MAX_TOKENS = 1600
STAGE_A_REPAIR_MAX_TOKENS = 900
STAGE_B_TEMPERATURE = 0.0
STAGE_B_MAX_TOKENS = 2400


class GenerationStageError(RuntimeError):
    def __init__(
        self,
        *,
        stage: str,
        cause: Exception,
        attempt_log: list[dict[str, Any]],
    ) -> None:
        super().__init__(f"{stage} failed after {len(attempt_log)} recorded attempts: {cause}")
        self.stage = stage
        self.cause = cause
        self.attempt_log = list(attempt_log)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def selected_rows(
    rows: list[dict[str, Any]], start: int, maximum: int | None
) -> list[dict[str, Any]]:
    result = rows[start:]
    return result if maximum is None else result[:maximum]


def prompt_template_contract() -> dict[str, Any]:
    stage_a = {
        "system_sha256": prompt_sha256(DISTRACTOR_CANDIDATE_SYSTEM_PROMPT),
        "user_template_sha256": prompt_sha256(DISTRACTOR_CANDIDATE_USER_TEMPLATE),
        "bundle_sha256": sha256_bytes(
            canonical_json_bytes(
                {
                    "system": DISTRACTOR_CANDIDATE_SYSTEM_PROMPT,
                    "user_template": DISTRACTOR_CANDIDATE_USER_TEMPLATE,
                }
            )
        ),
    }
    stage_b = {
        "system_sha256": prompt_sha256(DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT),
        "user_template_sha256": prompt_sha256(DISTRACTOR_STANDARDIZATION_USER_TEMPLATE),
        "bundle_sha256": sha256_bytes(
            canonical_json_bytes(
                {
                    "system": DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT,
                    "user_template": DISTRACTOR_STANDARDIZATION_USER_TEMPLATE,
                }
            )
        ),
    }
    stage_a_repair = {
        "system_sha256": prompt_sha256(DISTRACTOR_REPAIR_SYSTEM_PROMPT),
        "user_template_sha256": prompt_sha256(DISTRACTOR_REPAIR_USER_TEMPLATE),
        "bundle_sha256": sha256_bytes(
            canonical_json_bytes(
                {
                    "system": DISTRACTOR_REPAIR_SYSTEM_PROMPT,
                    "user_template": DISTRACTOR_REPAIR_USER_TEMPLATE,
                }
            )
        ),
    }
    return {
        "stage_a_candidate_generation": stage_a,
        "stage_a_error_materialization": stage_a_repair,
        "stage_b_joint_standardization": stage_b,
        "bundle_sha256": sha256_bytes(
            canonical_json_bytes(
                {
                    "stage_a": stage_a,
                    "stage_a_repair": stage_a_repair,
                    "stage_b": stage_b,
                }
            )
        ),
    }


def implementation_contract() -> dict[str, str]:
    return {
        "generator_sha256": sha256_file(Path(__file__)),
        "common_sha256": sha256_file(COMMON_PATH),
    }


def _call_stage_a(
    *, client: ChatClient, row: dict[str, Any], retries: int
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    retry_error: str | None = None
    attempt_log: list[dict[str, Any]] = []
    retained: list[dict[str, str]] = []
    retained_sources: list[dict[str, Any]] = []
    repair_specs: list[str] = []

    def perform(attempt: int, previous: Exception | None):
        nonlocal retry_error
        if previous is not None:
            retry_error = f"{type(previous).__name__}: {previous}"
        user_prompt = build_distractor_candidate_user_prompt(row, retry_error)
        raw_response, api_meta = client.chat_raw(
            system=DISTRACTOR_CANDIDATE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=STAGE_A_TEMPERATURE,
            max_tokens=STAGE_A_MAX_TOKENS,
        )
        attempt_evidence = {
            "stage": "stage_a_candidate_generation",
            "attempt": attempt,
            "raw_response": raw_response,
            "raw_response_sha256": sha256_bytes(raw_response.encode("utf-8")),
            "system_prompt_sha256": prompt_sha256(DISTRACTOR_CANDIDATE_SYSTEM_PROMPT),
            "user_prompt_sha256": prompt_sha256(user_prompt),
            "prompt_bundle_sha256": prompt_bundle_sha256(
                DISTRACTOR_CANDIDATE_SYSTEM_PROMPT, user_prompt
            ),
            "api_meta": api_meta,
        }
        try:
            retained_before = len(retained)
            parsed = parse_json_payload(raw_response)
            known_specs = {normalize_text(value) for value in repair_specs}
            for item in parsed.get("distractors") or []:
                if not isinstance(item, dict):
                    continue
                spec = str(item.get("decisive_factual_error") or "").strip()
                spec_key = normalize_text(spec)
                if (
                    spec
                    and spec_key not in known_specs
                    and '"' not in spec
                    and "\n" not in spec
                    and token_count(spec) <= 12
                ):
                    repair_specs.append(spec)
                    known_specs.add(spec_key)
            valid_items, item_issues = collect_individually_valid_distractor_candidates(
                parsed, str(row["answer"])
            )
            retained_texts = {normalize_text(item["text"]) for item in retained}
            retained_errors = {
                normalize_text(item["decisive_factual_error"]) for item in retained
            }
            for item in valid_items:
                if len(retained) == 3:
                    break
                text_key = normalize_text(item["text"])
                error_key = normalize_text(item["decisive_factual_error"])
                if text_key in retained_texts or error_key in retained_errors:
                    continue
                retained.append(item)
                retained_sources.append({"attempt": attempt, **item})
                retained_texts.add(text_key)
                retained_errors.add(error_key)
            attempt_evidence["retained_candidate_count"] = len(retained)
            attempt_evidence["item_validation_issues"] = item_issues
            if len(retained) < 3:
                issue = item_issues[0] if item_issues else "no new distinct candidate"
                raise ValueError(
                    f"retained {len(retained)} of 3 candidates across retries; {issue}"
                )
            candidates = validate_distractor_candidates(
                {"distractors": retained[:3]}, str(row["answer"])
            )
        except Exception as exc:
            attempt_evidence.setdefault("retained_candidate_count", len(retained))
            attempt_evidence.setdefault("item_validation_issues", [])
            attempt_evidence["validation_status"] = "partial" if retained else "failed"
            attempt_evidence["validation_error"] = f"{type(exc).__name__}: {exc}"
            attempt_log.append(attempt_evidence)
            raise
        attempt_evidence["validation_status"] = (
            "passed_accumulated" if retained_before else "passed"
        )
        attempt_evidence["validation_error"] = None
        attempt_log.append(attempt_evidence)
        evidence = {
            **attempt_evidence,
            "attempt_log": list(attempt_log),
            "selected_candidate_sources": retained_sources[:3],
        }
        return candidates, evidence, attempt

    try:
        candidates, evidence, attempts = call_with_retries(perform, retries=retries)
    except Exception as joint_exc:
        repair_log: list[dict[str, Any]] = []
        last_repair_exc: Exception | None = None
        for error_spec in repair_specs:
            if len(retained) == 3:
                break
            if normalize_text(error_spec) in {
                normalize_text(item["decisive_factual_error"]) for item in retained
            }:
                continue
            repair_retry_error: str | None = None

            def perform_repair(attempt: int, previous: Exception | None):
                nonlocal repair_retry_error
                if previous is not None:
                    repair_retry_error = f"{type(previous).__name__}: {previous}"
                user_prompt = build_distractor_repair_user_prompt(
                    row, error_spec, repair_retry_error
                )
                raw_response, api_meta = client.chat_raw(
                    system=DISTRACTOR_REPAIR_SYSTEM_PROMPT,
                    user=user_prompt,
                    temperature=STAGE_A_TEMPERATURE,
                    max_tokens=STAGE_A_REPAIR_MAX_TOKENS,
                )
                repair_evidence = {
                    "stage": "stage_a_error_materialization",
                    "error_spec": error_spec,
                    "attempt": attempt,
                    "raw_response": raw_response,
                    "raw_response_sha256": sha256_bytes(raw_response.encode("utf-8")),
                    "system_prompt_sha256": prompt_sha256(
                        DISTRACTOR_REPAIR_SYSTEM_PROMPT
                    ),
                    "user_prompt_sha256": prompt_sha256(user_prompt),
                    "prompt_bundle_sha256": prompt_bundle_sha256(
                        DISTRACTOR_REPAIR_SYSTEM_PROMPT, user_prompt
                    ),
                    "api_meta": api_meta,
                }
                try:
                    payload = parse_json_payload(raw_response)
                    if set(payload) != {"text"}:
                        raise ValueError("repair response must contain exactly the text field")
                    text = str(payload.get("text") or "").strip()
                    text_key = normalize_text(text)
                    if not text:
                        raise ValueError("repair text is empty")
                    if text_key == normalize_text(row["answer"]):
                        raise ValueError("repair text equals the reference")
                    if text_key in {normalize_text(item["text"]) for item in retained}:
                        raise ValueError("repair text duplicates a retained candidate")
                except Exception as exc:
                    repair_evidence["validation_status"] = "failed"
                    repair_evidence["validation_error"] = f"{type(exc).__name__}: {exc}"
                    repair_log.append(repair_evidence)
                    raise
                repair_evidence["validation_status"] = "passed"
                repair_evidence["validation_error"] = None
                repair_log.append(repair_evidence)
                return text, repair_evidence, attempt

            try:
                text, repair_evidence, _repair_attempts = call_with_retries(
                    perform_repair, retries=retries
                )
            except Exception as repair_exc:
                last_repair_exc = repair_exc
                continue
            retained.append(
                {"text": text, "decisive_factual_error": error_spec}
            )
            retained_sources.append(
                {
                    "stage": "stage_a_error_materialization",
                    "attempt": repair_evidence["attempt"],
                    "text": text,
                    "decisive_factual_error": error_spec,
                }
            )
        if len(retained) < 3:
            raise GenerationStageError(
                stage=(
                    "stage_a_error_materialization"
                    if last_repair_exc is not None
                    else "stage_a_candidate_generation"
                ),
                cause=last_repair_exc or joint_exc,
                attempt_log=[*attempt_log, *repair_log],
            ) from (last_repair_exc or joint_exc)
        candidates = validate_distractor_candidates(
            {"distractors": retained[:3]}, str(row["answer"])
        )
        evidence = {
            **attempt_log[-1],
            "attempt_log": list(attempt_log),
            "selected_candidate_sources": retained_sources[:3],
            "recovery_mode": "per_candidate_error_materialization",
            "repair_log": repair_log,
            "repair_attempts": len(repair_log),
            "retained_candidate_count": len(retained),
        }
        attempts = len(attempt_log)
    evidence["attempts"] = attempts
    return candidates, evidence


def _call_stage_b(
    *,
    client: ChatClient,
    row: dict[str, Any],
    candidates: list[dict[str, str]],
    retries: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    retry_error: str | None = None
    attempt_log: list[dict[str, Any]] = []

    def perform(attempt: int, previous: Exception | None):
        nonlocal retry_error
        if previous is not None:
            retry_error = f"{type(previous).__name__}: {previous}"
        user_prompt = build_distractor_standardization_user_prompt(
            row, candidates, retry_error
        )
        raw_response, api_meta = client.chat_raw(
            system=DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=STAGE_B_TEMPERATURE,
            max_tokens=STAGE_B_MAX_TOKENS,
        )
        attempt_evidence = {
            "attempt": attempt,
            "raw_response": raw_response,
            "raw_response_sha256": sha256_bytes(raw_response.encode("utf-8")),
            "system_prompt_sha256": prompt_sha256(DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT),
            "user_prompt_sha256": prompt_sha256(user_prompt),
            "prompt_bundle_sha256": prompt_bundle_sha256(
                DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT, user_prompt
            ),
            "api_meta": api_meta,
        }
        try:
            standardized = validate_standardized_options(
                parse_json_payload(raw_response), str(row["answer"]), candidates
            )
        except Exception as exc:
            attempt_evidence["validation_status"] = "failed"
            attempt_evidence["validation_error"] = f"{type(exc).__name__}: {exc}"
            attempt_log.append(attempt_evidence)
            raise
        attempt_evidence["validation_status"] = "passed"
        attempt_evidence["validation_error"] = None
        attempt_log.append(attempt_evidence)
        evidence = {**attempt_evidence, "attempt_log": list(attempt_log)}
        return standardized, evidence, attempt

    try:
        standardized, evidence, attempts = call_with_retries(perform, retries=retries)
    except Exception as exc:
        raise GenerationStageError(
            stage="stage_b_joint_standardization",
            cause=exc,
            attempt_log=attempt_log,
        ) from exc
    evidence["attempts"] = attempts
    return standardized, evidence


def _normalized_stage_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    raw_response = str(evidence["raw_response"])
    return {
        **evidence,
        "raw_response": raw_response,
        "raw_response_sha256": sha256_bytes(raw_response.encode("utf-8")),
    }


def build_output_row(
    *,
    row: dict[str, Any],
    manifest_sha: str,
    candidates: list[dict[str, str]],
    standardized: dict[str, Any],
    stage_a_evidence: dict[str, Any],
    stage_b_evidence: dict[str, Any],
) -> dict[str, Any]:
    original_reference = str(row["answer"])
    standardized_reference = str(standardized["standardized_reference"])
    distractors = [
        {**item, "token_count": token_count(item["text"])}
        for item in standardized["distractors"]
    ]
    return {
        "schema_version": "videoespresso_ds_distractor_v2",
        "protocol_version": PROTOCOL_VERSION,
        "id": row["id"],
        "sample_id": row.get("sample_id"),
        "qa_id": row.get("qa_id"),
        "source": row.get("source"),
        "task": row.get("task"),
        "reasoning_axis": row.get("reasoning_axis"),
        "question": row["question"],
        "original_reference": original_reference,
        "reference_answer": original_reference,
        "standardized_reference": standardized_reference,
        "reference_token_count": token_count(original_reference),
        "standardized_reference_token_count": token_count(standardized_reference),
        "stage_a_candidates": candidates,
        "distractors": distractors,
        "model": MODEL_NAME,
        "manifest_sha256": manifest_sha,
        "prompt_templates_sha256": prompt_template_contract()["bundle_sha256"],
        "generation_stages": {
            "candidate_generation": _normalized_stage_evidence(stage_a_evidence),
            "joint_standardization": _normalized_stage_evidence(stage_b_evidence),
        },
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    manifest_sha = sha256_file(args.manifest)
    freeze = read_json(args.freeze_summary)
    expected_sha = ((freeze.get("artifacts") or {}).get("answer_eval") or {}).get("sha256")
    if freeze.get("quality_gate_pass") is not True or expected_sha != manifest_sha:
        raise RuntimeError("Frozen manifest quality/SHA contract failed")
    manifest_rows = read_jsonl(args.manifest)
    if len(manifest_rows) != args.expected_rows:
        raise RuntimeError(f"Manifest rows {len(manifest_rows)} != expected {args.expected_rows}")
    chosen = selected_rows(manifest_rows, args.start_index, args.max_rows)
    if not chosen:
        raise RuntimeError("Selected distractor scope is empty")
    if not PROVENANCE_PATH.is_file():
        raise FileNotFoundError(f"Missing prompt provenance: {PROVENANCE_PATH}")

    config = load_api_config(args.config)
    client = ChatClient(config)
    template_contract = prompt_template_contract()
    failure_log = args.output.with_suffix(args.output.suffix + ".failures.jsonl")
    run_contract = {
        "schema_version": "videoespresso_ds_distractor_metadata_v2",
        "protocol_version": PROTOCOL_VERSION,
        "construction": "two_stage_candidate_then_joint_standardization",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_sha,
        "freeze_summary_sha256": sha256_file(args.freeze_summary),
        "model": config.model,
        "model_substitution": "GPT-4o_to_deepseek-v4-flash",
        "config_path": config.config_path,
        "prompt_templates": template_contract,
        "implementation": implementation_contract(),
        "prompt_provenance": str(PROVENANCE_PATH.resolve()),
        "prompt_provenance_sha256": sha256_file(PROVENANCE_PATH),
        "stage_a": {
            "temperature": STAGE_A_TEMPERATURE,
            "max_tokens": STAGE_A_MAX_TOKENS,
            "thinking": {"type": "disabled"},
        },
        "stage_b": {
            "temperature": STAGE_B_TEMPERATURE,
            "max_tokens": STAGE_B_MAX_TOKENS,
            "thinking": {"type": "disabled"},
            "length_balance_contract": stage_b_length_balance_contract(),
            "factual_error_labels": "inherited_immutably_from_stage_a",
        },
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "selected_ids": [str(row["id"]) for row in chosen],
        "failure_log": str(failure_log.resolve()),
    }
    if args.resume:
        if not args.output.exists() or not args.metadata.exists():
            raise FileNotFoundError("Resume requires existing output and metadata")
        if read_json(args.metadata) != run_contract:
            raise RuntimeError("Resume metadata does not match the current run contract")
    else:
        if (
            args.output.exists()
            or args.summary.exists()
            or args.metadata.exists()
            or failure_log.exists()
        ):
            raise FileExistsError("Refusing to overwrite distractor output, summary, or metadata")
        write_json(args.metadata, run_contract)

    existing_rows = read_jsonl(args.output) if args.output.exists() else []
    existing_ids = [str(row.get("id")) for row in existing_rows]
    if len(existing_ids) != len(set(existing_ids)):
        raise RuntimeError("Existing distractor output has duplicate IDs")
    expected_prefix = [str(row["id"]) for row in chosen[: len(existing_rows)]]
    if existing_ids != expected_prefix:
        raise RuntimeError("Existing distractor output is not an exact selected-ID prefix")

    for ordinal, row in enumerate(
        chosen[len(existing_rows) :], start=len(existing_rows) + 1
    ):
        try:
            candidates, stage_a_evidence = _call_stage_a(
                client=client, row=row, retries=args.retries
            )
            standardized, stage_b_evidence = _call_stage_b(
                client=client, row=row, candidates=candidates, retries=args.retries
            )
        except GenerationStageError as exc:
            append_jsonl(
                failure_log,
                {
                    "schema_version": "videoespresso_ds_distractor_failure_v1",
                    "protocol_version": PROTOCOL_VERSION,
                    "id": row["id"],
                    "ordinal": ordinal,
                    "stage": exc.stage,
                    "error_type": type(exc.cause).__name__,
                    "error": str(exc.cause),
                    "attempt_log": exc.attempt_log,
                    "manifest_sha256": manifest_sha,
                    "prompt_templates": template_contract,
                },
            )
            raise
        output_row = build_output_row(
            row=row,
            manifest_sha=manifest_sha,
            candidates=candidates,
            standardized=standardized,
            stage_a_evidence=stage_a_evidence,
            stage_b_evidence=stage_b_evidence,
        )
        append_jsonl(args.output, output_row)
        print(
            json.dumps(
                {
                    "stage": "distractors_two_stage",
                    "completed": ordinal,
                    "total": len(chosen),
                    "id": row["id"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    final_rows = read_jsonl(args.output)
    final_ids = [str(row["id"]) for row in final_rows]
    selected_ids = [str(row["id"]) for row in chosen]
    if final_ids != selected_ids or len(final_ids) != len(set(final_ids)):
        raise RuntimeError("Final distractor ID contract failed")
    if any(
        len(row.get("distractors") or []) != 3
        or not row.get("original_reference")
        or not row.get("standardized_reference")
        for row in final_rows
    ):
        raise RuntimeError("Final two-stage distractor contract failed")
    summary = {
        "schema_version": "videoespresso_ds_distractor_summary_v2",
        "success": True,
        "protocol_version": PROTOCOL_VERSION,
        "construction": "two_stage_candidate_then_joint_standardization",
        "model": MODEL_NAME,
        "manifest_sha256": manifest_sha,
        "prompt_templates": template_contract,
        "implementation": implementation_contract(),
        "prompt_provenance_sha256": sha256_file(PROVENANCE_PATH),
        "selected_rows": len(chosen),
        "output_rows": len(final_rows),
        "unique_ids": len(set(final_ids)),
        "distractor_count": sum(len(row["distractors"]) for row in final_rows),
        "api_call_count_minimum": len(final_rows) * 2,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "metadata": str(args.metadata.resolve()),
        "metadata_sha256": sha256_file(args.metadata),
        "runtime_sec": time.perf_counter() - started,
        "errors": [],
        "failure_log": str(failure_log.resolve()),
        "failure_count": len(read_jsonl(failure_log)) if failure_log.exists() else 0,
    }
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

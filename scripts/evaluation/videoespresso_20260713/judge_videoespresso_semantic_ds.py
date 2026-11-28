from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from videoespresso_ds_semantic_common import (
    DEFAULT_CONFIG_PATH,
    JUDGE_SYSTEM_PROMPT,
    MODEL_NAME,
    PROTOCOL_VERSION,
    ChatClient,
    append_jsonl,
    blinded_candidates,
    build_judge_user_prompt,
    call_with_retries,
    load_api_config,
    prompt_sha256,
    read_json,
    read_jsonl,
    semantic_verdict,
    sha256_file,
    validate_scores,
    write_json,
)


STRICT_CONTRACT = {
    "duplicates": 0,
    "missing": 0,
    "unexpected": 0,
    "errors": 0,
    "manifest_sha_unchanged": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze-summary", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--merge-summary", type=Path, required=True)
    parser.add_argument("--distractors", type=Path, required=True)
    parser.add_argument("--distractor-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--expected-rows", type=int, default=468)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--threshold", type=float, default=80.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    manifest_sha = sha256_file(args.manifest)
    prediction_sha = sha256_file(args.predictions)
    distractor_sha = sha256_file(args.distractors)
    freeze = read_json(args.freeze_summary)
    merge = read_json(args.merge_summary)
    distractor_summary = read_json(args.distractor_summary)
    expected_manifest_sha = ((freeze.get("artifacts") or {}).get("answer_eval") or {}).get("sha256")
    if freeze.get("quality_gate_pass") is not True or expected_manifest_sha != manifest_sha:
        raise RuntimeError("Frozen manifest contract failed")
    expected_strict = {**STRICT_CONTRACT, "rows": args.expected_rows, "unique_ids": args.expected_rows, "status_ok": args.expected_rows}
    if merge.get("valid") is not True or merge.get("strict_contract") != expected_strict:
        raise RuntimeError("Strict prediction merge contract failed")
    if merge.get("output_sha256") != prediction_sha or merge.get("manifest_sha256") != manifest_sha:
        raise RuntimeError("Prediction merge SHA contract failed")
    if distractor_summary.get("success") is not True or distractor_summary.get("output_sha256") != distractor_sha:
        raise RuntimeError("Distractor summary/SHA contract failed")
    if distractor_summary.get("manifest_sha256") != manifest_sha:
        raise RuntimeError("Distractor manifest SHA contract failed")

    manifest_rows = read_jsonl(args.manifest)
    predictions = read_jsonl(args.predictions)
    distractor_rows = read_jsonl(args.distractors)
    if not (len(manifest_rows) == len(predictions) == args.expected_rows):
        raise RuntimeError("Manifest/prediction full-row contract failed")
    manifest_ids = [str(row["id"]) for row in manifest_rows]
    prediction_ids = [str(row["id"]) for row in predictions]
    if prediction_ids != manifest_ids or any(row.get("status") != "ok" for row in predictions):
        raise RuntimeError("Prediction ID/status contract failed")
    distractor_map = {str(row["id"]): row for row in distractor_rows}
    if len(distractor_map) != len(distractor_rows):
        raise RuntimeError("Duplicate distractor IDs")

    selected_manifest = manifest_rows[args.start_index :]
    if args.max_rows is not None:
        selected_manifest = selected_manifest[: args.max_rows]
    selected_ids = [str(row["id"]) for row in selected_manifest]
    if set(selected_ids) - set(distractor_map):
        raise RuntimeError("Selected IDs missing distractors")
    prediction_map = {str(row["id"]): row for row in predictions}

    config = load_api_config(args.config)
    client = ChatClient(config)
    model_names = sorted({str(prediction_map[row_id].get("model_name")) for row_id in selected_ids})
    if len(model_names) != 1:
        raise RuntimeError(f"Expected one prediction model, got {model_names}")
    run_contract = {
        "schema_version": "videoespresso_ds_judge_metadata_v1",
        "protocol_version": PROTOCOL_VERSION,
        "manifest_sha256": manifest_sha,
        "prediction_sha256": prediction_sha,
        "distractor_sha256": distractor_sha,
        "judge_model": config.model,
        "prediction_model": model_names[0],
        "config_path": config.config_path,
        "system_prompt_sha256": prompt_sha256(JUDGE_SYSTEM_PROMPT),
        "temperature": 0.0,
        "max_tokens": 1100,
        "threshold": args.threshold,
        "start_index": args.start_index,
        "max_rows": args.max_rows,
        "selected_ids": selected_ids,
    }
    if args.resume:
        if not args.output.exists() or not args.metadata.exists():
            raise FileNotFoundError("Resume requires existing output and metadata")
        if read_json(args.metadata) != run_contract:
            raise RuntimeError("Resume metadata does not match current judge contract")
    else:
        if args.output.exists() or args.summary.exists() or args.metadata.exists():
            raise FileExistsError("Refusing to overwrite judge output, summary, or metadata")
        write_json(args.metadata, run_contract)

    existing_rows = read_jsonl(args.output) if args.output.exists() else []
    existing_ids = [str(row.get("id")) for row in existing_rows]
    if existing_ids != selected_ids[: len(existing_ids)] or len(existing_ids) != len(set(existing_ids)):
        raise RuntimeError("Existing judge output is not an exact selected-ID prefix")

    for ordinal, row_id in enumerate(selected_ids[len(existing_rows) :], start=len(existing_rows) + 1):
        manifest_row = selected_manifest[ordinal - 1]
        prediction = prediction_map[row_id]
        distractor_row = distractor_map[row_id]
        candidates, reference_id = blinded_candidates(
            row_id=row_id,
            prediction_sha256=prediction_sha,
            reference=str(manifest_row["answer"]),
            distractors=distractor_row["distractors"],
        )
        retry_error: str | None = None

        def perform(attempt: int, previous: Exception | None):
            nonlocal retry_error
            if previous is not None:
                retry_error = f"{type(previous).__name__}: {previous}"
            payload, api_meta = client.chat_json(
                system=JUDGE_SYSTEM_PROMPT,
                user=build_judge_user_prompt(
                    str(manifest_row["question"]),
                    str(prediction["parsed_answer"]),
                    candidates,
                    retry_error,
                ),
                temperature=0.0,
                max_tokens=1100,
            )
            scores = validate_scores(payload, [candidate["candidate_id"] for candidate in candidates])
            return scores, api_meta, attempt

        scores, api_meta, attempts = call_with_retries(perform, retries=args.retries)
        scored_candidates = []
        distractor_scores = []
        reference_score = None
        for candidate in candidates:
            candidate_id = candidate["candidate_id"]
            score = scores[candidate_id]
            scored = {
                "candidate_id": candidate_id,
                "kind": candidate["kind"],
                "source_index": candidate["source_index"],
                "candidate_sha256": sha256_file_text(candidate["text"]),
                "similarity": score["similarity"],
                "reason": score["reason"],
            }
            scored_candidates.append(scored)
            if candidate_id == reference_id:
                reference_score = float(score["similarity"])
            else:
                distractor_scores.append(float(score["similarity"]))
        assert reference_score is not None
        verdict = semantic_verdict(reference_score, distractor_scores, threshold=args.threshold)
        output_row = {
            "schema_version": "videoespresso_ds_semantic_judgment_v1",
            "protocol_version": PROTOCOL_VERSION,
            "id": row_id,
            "sample_id": manifest_row.get("sample_id"),
            "qa_id": manifest_row.get("qa_id"),
            "source": manifest_row.get("source"),
            "task": manifest_row.get("task"),
            "cohort": manifest_row.get("cohort"),
            "reasoning_axis": manifest_row.get("reasoning_axis"),
            "quality_issues": (manifest_row.get("quality") or {}).get("issues") or [],
            "question": manifest_row["question"],
            "reference_answer": manifest_row["answer"],
            "prediction": prediction["parsed_answer"],
            "prediction_model": prediction["model_name"],
            "judge_model": MODEL_NAME,
            "manifest_sha256": manifest_sha,
            "prediction_sha256": prediction_sha,
            "distractor_sha256": distractor_sha,
            "system_prompt_sha256": prompt_sha256(JUDGE_SYSTEM_PROMPT),
            "reference_candidate_id": reference_id,
            "candidate_scores": scored_candidates,
            **verdict,
            "attempts": attempts,
            "api_meta": api_meta,
        }
        append_jsonl(args.output, output_row)
        print(json.dumps({"stage": "judge", "model": model_names[0], "completed": ordinal, "total": len(selected_ids), "id": row_id, "correct": verdict["correct"]}, ensure_ascii=False), flush=True)

    final_rows = read_jsonl(args.output)
    final_ids = [str(row["id"]) for row in final_rows]
    if final_ids != selected_ids or len(final_ids) != len(set(final_ids)):
        raise RuntimeError("Final judge ID contract failed")
    failure_counts: dict[str, int] = {}
    for row in final_rows:
        key = str(row.get("failure_reason") or "correct")
        failure_counts[key] = failure_counts.get(key, 0) + 1
    summary = {
        "schema_version": "videoespresso_ds_semantic_judge_summary_v1",
        "success": True,
        "protocol_version": PROTOCOL_VERSION,
        "judge_model": MODEL_NAME,
        "prediction_model": model_names[0],
        "manifest_sha256": manifest_sha,
        "prediction_sha256": prediction_sha,
        "distractor_sha256": distractor_sha,
        "system_prompt_sha256": prompt_sha256(JUDGE_SYSTEM_PROMPT),
        "threshold": args.threshold,
        "selected_rows": len(selected_ids),
        "output_rows": len(final_rows),
        "unique_ids": len(set(final_ids)),
        "correct": sum(bool(row["correct"]) for row in final_rows),
        "accuracy": sum(bool(row["correct"]) for row in final_rows) / len(final_rows),
        "failure_counts": dict(sorted(failure_counts.items())),
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "metadata": str(args.metadata.resolve()),
        "metadata_sha256": sha256_file(args.metadata),
        "runtime_sec": time.perf_counter() - started,
        "errors": [],
    }
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def sha256_file_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

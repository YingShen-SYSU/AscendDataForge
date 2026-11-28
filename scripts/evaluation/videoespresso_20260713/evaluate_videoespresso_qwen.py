from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from videoespresso_eval_common import (
    canonical_json_bytes,
    exact_match,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    token_f1,
    write_json,
)
from videoespresso_strict_pyav import BACKEND_NAME, install_strict_pyav_backend


SYSTEM_PROMPT = (
    "You answer questions using only the visual and temporal evidence in the provided video. "
    "Return only a concise final answer. Do not provide reasoning, preambles, or confidence statements."
)


def evaluation_reference(row: dict[str, Any]) -> str:
    return str(row.get("reference_answer") or row.get("answer") or "")


def validate_effective_media(row: dict[str, Any]) -> str | None:
    video = row.get("video") or {}
    path = Path(str(video.get("path") or ""))
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_sha = video.get("sha256")
    if not expected_sha:
        return None
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Effective media SHA-256 mismatch for {row.get('id')}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    return actual_sha


def build_target_model_messages(
    *,
    row: dict[str, Any],
    video_path: str,
    effective_nframes: int,
    min_pixels: int,
    max_pixels: int,
) -> list[dict[str, Any]]:
    """Build the option-free zero-shot prompt used for every evaluation route."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "nframes": effective_nframes,
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels,
                },
                {
                    "type": "text",
                    "text": f"Question: {row.get('question')}\nConcise answer:",
                },
            ],
        },
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze-summary", type=Path, required=True)
    parser.add_argument("--freeze-artifact-key", default="answer_eval")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nframes", type=int, default=16)
    parser.add_argument("--min-pixels", type=int, default=100352)
    parser.add_argument("--max-pixels", type=int, default=151200)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-on-error", action="store_true")
    return parser.parse_args()


def selected_file_hashes(model_path: Path) -> dict[str, str]:
    names = (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors.index.json",
    )
    result: dict[str, str] = {}
    for name in names:
        path = model_path / name
        if path.is_file():
            result[name] = sha256_file(path)
    return result


def weight_inventory(model_path: Path) -> list[dict[str, int | str]]:
    return [
        {"name": path.name, "size_bytes": path.stat().st_size}
        for path in sorted(model_path.glob("*.safetensors"))
    ]


def tensor_shape(value: Any) -> Any:
    if hasattr(value, "shape"):
        return list(value.shape)
    if isinstance(value, list):
        return [tensor_shape(item) for item in value]
    return None


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


SUPPORTED_MODEL_TYPES = {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"}
VIDEO_FRAME_FACTOR = 2


def model_contract(model_path: Path) -> dict[str, Any]:
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = read_json(config_path)
    model_type = str(config.get("model_type") or "")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise RuntimeError(f"Unsupported model_type: {model_type or '<missing>'}")
    is_qwen3 = model_type.startswith("qwen3_vl")
    return {
        "model_type": model_type,
        "is_qwen3": is_qwen3,
        "expected_image_patch_size": 16 if is_qwen3 else 14,
    }


def validate_manifest_freeze_contract(
    manifest: Path,
    freeze: dict[str, Any],
    *,
    artifact_key: str = "answer_eval",
) -> str:
    manifest_sha = sha256_file(manifest)
    expected_sha = ((freeze.get("artifacts") or {}).get(artifact_key) or {}).get("sha256")
    if not expected_sha:
        raise RuntimeError(f"Freeze summary lacks the {artifact_key} SHA-256")
    if expected_sha != manifest_sha:
        raise RuntimeError("Manifest SHA-256 does not match the passed freeze summary")
    return manifest_sha


def normalize_video_kwargs(
    video_kwargs: dict[str, Any] | None,
    *,
    is_qwen3: bool,
    video_count: int,
) -> dict[str, Any]:
    normalized = dict(video_kwargs or {})
    fps = normalized.get("fps")
    if not is_qwen3 and isinstance(fps, (list, tuple)):
        if video_count != 1 or len(fps) != 1:
            raise RuntimeError(
                "Qwen2.5 fps compatibility normalization requires exactly one video and one fps value"
            )
        normalized["fps"] = fps[0]
    return normalized


def select_effective_nframes(row: dict[str, Any], requested_nframes: int) -> tuple[int, int, str]:
    if requested_nframes < VIDEO_FRAME_FACTOR or requested_nframes % VIDEO_FRAME_FACTOR:
        raise RuntimeError(
            f"Requested nframes must be an even integer >= {VIDEO_FRAME_FACTOR}: {requested_nframes}"
        )
    media_audit = ((row.get("video") or {}).get("media_audit") or {})
    raw_total = media_audit.get("nb_frames")
    frame_count_source = "nb_frames"
    try:
        total_frames = int(raw_total)
    except (TypeError, ValueError):
        try:
            duration_sec = float(media_audit["duration_sec"])
            fps = float(Fraction(str(media_audit["avg_frame_rate"])))
            total_frames = int(round(duration_sec * fps))
            frame_count_source = "duration_x_avg_frame_rate"
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise RuntimeError(
                f"Cannot establish a media frame count for {row.get('id')}: "
                f"nb_frames={raw_total}, duration={media_audit.get('duration_sec')}, "
                f"avg_frame_rate={media_audit.get('avg_frame_rate')}"
            ) from exc
    maximum_valid = (total_frames // VIDEO_FRAME_FACTOR) * VIDEO_FRAME_FACTOR
    if maximum_valid < VIDEO_FRAME_FACTOR:
        raise RuntimeError(f"Video has fewer than two decodable frames: {row.get('id')}")
    return min(requested_nframes, maximum_valid), total_frames, frame_count_source


def load_existing_ids(path: Path, selected_ids: set[str]) -> set[str]:
    if not path.is_file():
        return set()
    rows = list(read_jsonl(path))
    ids = [str(row.get("id")) for row in rows if row.get("id")]
    if len(ids) != len(rows):
        raise RuntimeError("Resume refused because an existing row lacks an ID")
    if len(set(ids)) != len(ids):
        raise RuntimeError("Resume refused because existing output has duplicate IDs")
    unexpected = sorted(set(ids) - selected_ids)
    if unexpected:
        raise RuntimeError(f"Resume refused because existing output has {len(unexpected)} unexpected IDs")
    failed = [row["id"] for row in rows if row.get("status") != "ok"]
    if failed:
        raise RuntimeError(
            "Resume refused because existing output contains non-ok rows; "
            "preserve it and start a versioned attempt"
        )
    return set(ids)


def validate_cache_environment(output: Path) -> dict[str, str]:
    names = (
        "TMPDIR",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
    )
    values = {name: os.environ.get(name, "") for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(f"Required cache environment variables are missing: {missing}")
    for name, value in values.items():
        resolved = Path(value).expanduser().resolve()
        if str(resolved).startswith("/home/"):
            raise RuntimeError(f"{name} must not point into /home: {resolved}")
        resolved.mkdir(parents=True, exist_ok=True)
    if str(output.resolve()).startswith("/home/"):
        raise RuntimeError(f"Evaluation output must not be written under /home: {output}")
    return values


def main() -> int:
    args = parse_args()
    freeze = read_json(args.freeze_summary)
    if freeze.get("quality_gate_pass") is not True:
        raise RuntimeError(f"Quality gate is not passed: {args.freeze_summary}")
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    contract = model_contract(args.model_path)
    rows = list(read_jsonl(args.manifest))
    if not rows:
        raise RuntimeError("Evaluation manifest is empty")
    if args.expected_rows is not None and len(rows) != args.expected_rows:
        raise RuntimeError(
            f"Manifest row count {len(rows)} does not match expected {args.expected_rows}"
        )
    rows = rows[args.start_index :]
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    if not rows:
        raise RuntimeError("No rows remain after start/max-row selection")
    selected_ids = {str(row["id"]) for row in rows}
    if len(selected_ids) != len(rows):
        raise RuntimeError("Selected manifest contains duplicate IDs")
    media_sha_by_id = {
        str(row["id"]): validate_effective_media(row)
        for row in rows
    }
    frame_plan = {
        str(row["id"]): select_effective_nframes(row, args.nframes)
        for row in rows
    }
    effective_nframes_counts: dict[str, int] = {}
    for effective_nframes, _, _ in frame_plan.values():
        key = str(effective_nframes)
        effective_nframes_counts[key] = effective_nframes_counts.get(key, 0) + 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache_environment = validate_cache_environment(args.output)
    meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    manifest_sha = validate_manifest_freeze_contract(
        args.manifest,
        freeze,
        artifact_key=args.freeze_artifact_key,
    )
    freeze_sha = sha256_file(args.freeze_summary)
    run_config = {
        "schema_version": "videoespresso_qwen_eval_v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_sha,
        "freeze_summary": str(args.freeze_summary.resolve()),
        "freeze_summary_sha256": freeze_sha,
        "freeze_artifact_key": args.freeze_artifact_key,
        "model_path": str(args.model_path.resolve()),
        "model_name": args.model_name,
        "model_type": contract["model_type"],
        "return_video_metadata": contract["is_qwen3"],
        "nframes": args.nframes,
        "nframes_policy": (
            "min(requested_nframes, largest_even_not_exceeding audited nb_frames; "
            "fallback round(duration_sec * avg_frame_rate))"
        ),
        "video_reader_backend": BACKEND_NAME,
        "effective_nframes_counts": dict(sorted(effective_nframes_counts.items())),
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "max_new_tokens": args.max_new_tokens,
        "attn_implementation": args.attn_implementation,
        "do_sample": False,
        "batch_size": 1,
        "system_prompt": SYSTEM_PROMPT,
        "start_index": args.start_index,
        "max_rows": args.max_rows,
    }
    run_config_sha = sha256_bytes(canonical_json_bytes(run_config))
    existing_ids: set[str] = set()
    if args.output.exists():
        if not args.resume:
            raise FileExistsError(f"Output already exists; pass --resume only after validating metadata: {args.output}")
        if not meta_path.is_file():
            raise RuntimeError("Resume refused because metadata sidecar is missing")
        existing_meta = read_json(meta_path)
        if existing_meta.get("run_config_sha256") != run_config_sha:
            raise RuntimeError("Resume refused because run configuration changed")
        existing_ids = load_existing_ids(args.output, selected_ids)
    elif args.resume:
        raise RuntimeError("--resume was requested but output does not exist")

    import torch
    import transformers
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForImageTextToText, AutoProcessor

    decoder_contract = install_strict_pyav_backend()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    model_inventory = {
        "selected_file_hashes": selected_file_hashes(args.model_path),
        "weight_shards": weight_inventory(args.model_path),
    }
    metadata = {
        "run_config": run_config,
        "run_config_sha256": run_config_sha,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_device_name": torch.cuda.get_device_name(0),
            "cache_environment": cache_environment,
        },
        "model_inventory": model_inventory,
        "decoder_contract": decoder_contract,
    }
    write_json(meta_path, metadata)

    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True, local_files_only=True)
    image_patch_size = int(getattr(processor.image_processor, "patch_size", 14))
    if image_patch_size != contract["expected_image_patch_size"]:
        raise RuntimeError(
            f"Unexpected processor patch size for {contract['model_type']}: "
            f"expected {contract['expected_image_patch_size']}, got {image_patch_size}"
        )
    metadata["processor_contract"] = {
        "model_type": contract["model_type"],
        "image_patch_size": image_patch_size,
        "return_video_metadata": contract["is_qwen3"],
        "do_resize": False,
    }
    write_json(meta_path, metadata)
    model = AutoModelForImageTextToText.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    model_device = next(model.parameters()).device

    attempted = 0
    completed = 0
    errors = 0
    started = time.time()
    mode = "a" if args.resume else "w"
    with args.output.open(mode, encoding="utf-8", newline="\n") as handle:
        for row_index, row in enumerate(rows, start=args.start_index):
            row_id = str(row["id"])
            if row_id in existing_ids:
                continue
            attempted += 1
            started_row = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            result: dict[str, Any] = {
                "schema_version": "videoespresso_qwen_prediction_v1",
                "id": row_id,
                "sample_id": row.get("sample_id"),
                "qa_id": row.get("qa_id"),
                "source": row.get("source"),
                "bench_index": row.get("bench_index"),
                "task": row.get("task"),
                "reasoning_axis": row.get("reasoning_axis"),
                "quality_issues": (row.get("quality") or {}).get("issues") or [],
                "video_path": (row.get("video") or {}).get("path"),
                "video_sha256": media_sha_by_id[row_id],
                "media_origin": (row.get("video") or {}).get("media_origin"),
                "media_override_id": (row.get("video") or {}).get("media_override_id"),
                "question": row.get("question"),
                "reference_answer": evaluation_reference(row),
                "original_answer": row.get("answer"),
                "model_name": args.model_name,
                "model_path": str(args.model_path.resolve()),
                "manifest_sha256": manifest_sha,
                "run_config_sha256": run_config_sha,
                "row_index": row_index,
                "requested_nframes": args.nframes,
            }
            try:
                video_path = str((row.get("video") or {}).get("path") or "")
                if not Path(video_path).is_file():
                    raise FileNotFoundError(video_path)
                effective_nframes, media_nb_frames, frame_count_source = frame_plan[row_id]
                result.update(
                    {
                        "effective_nframes": effective_nframes,
                        "media_nb_frames": media_nb_frames,
                        "frame_count_source": frame_count_source,
                    }
                )
                messages = build_target_model_messages(
                    row=row,
                    video_path=video_path,
                    effective_nframes=effective_nframes,
                    min_pixels=args.min_pixels,
                    max_pixels=args.max_pixels,
                )
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, raw_video_inputs, video_kwargs = process_vision_info(
                    messages,
                    return_video_kwargs=True,
                    image_patch_size=image_patch_size,
                    return_video_metadata=contract["is_qwen3"],
                )
                video_inputs = raw_video_inputs
                video_metadatas = None
                if contract["is_qwen3"]:
                    pairs = list(raw_video_inputs or [])
                    if not pairs or any(
                        not isinstance(item, (tuple, list)) or len(item) != 2 for item in pairs
                    ):
                        raise RuntimeError("Qwen3 video preprocessing did not return tensor/metadata pairs")
                    video_inputs = [item[0] for item in pairs]
                    video_metadatas = [item[1] for item in pairs]
                video_kwargs = normalize_video_kwargs(
                    video_kwargs,
                    is_qwen3=contract["is_qwen3"],
                    video_count=len(video_inputs or []),
                )
                processor_kwargs: dict[str, Any] = {
                    "text": [prompt],
                    "images": image_inputs,
                    "videos": video_inputs,
                    "padding": True,
                    "return_tensors": "pt",
                    **video_kwargs,
                }
                processor_kwargs["do_resize"] = False
                if contract["is_qwen3"]:
                    processor_kwargs["video_metadata"] = video_metadatas
                inputs = processor(**processor_kwargs)
                inputs = inputs.to(model_device)
                with torch.inference_mode():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    )
                trimmed = [output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)]
                response = processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()
                result.update(
                    {
                        "status": "ok",
                        "raw_response": response,
                        "parsed_answer": response,
                        "exact_match": exact_match(response, evaluation_reference(row)),
                        "token_f1": token_f1(response, evaluation_reference(row)),
                        "input_token_count": int(inputs.input_ids.shape[-1]),
                        "generated_token_count": int(trimmed[0].shape[-1]),
                        "video_input_shape": tensor_shape(video_inputs),
                        "image_patch_size": image_patch_size,
                        "model_type": contract["model_type"],
                        "return_video_metadata": contract["is_qwen3"],
                        "video_metadata_count": len(video_metadatas or []),
                        "do_resize": False,
                        "video_kwargs": jsonable(video_kwargs),
                        "video_reader_backend": BACKEND_NAME,
                        "runtime_sec": time.perf_counter() - started_row,
                        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                    }
                )
                completed += 1
            except Exception as exc:  # noqa: BLE001 - preserve per-row inference failures
                errors += 1
                result.update(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "runtime_sec": time.perf_counter() - started_row,
                        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                    }
                )
            handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            if result["status"] == "error" and args.fail_on_error:
                break

    output_rows = list(read_jsonl(args.output))
    output_ids = [str(row.get("id")) for row in output_rows if row.get("id")]
    duplicate_output_ids = len(output_ids) != len(set(output_ids))
    output_map = {str(row.get("id")): row for row in output_rows if row.get("id")}
    missing_output_ids = sorted(selected_ids - set(output_map))
    unexpected_output_ids = sorted(set(output_map) - selected_ids)
    unresolved_error_ids = sorted(
        row_id for row_id, row in output_map.items() if row.get("status") != "ok"
    )
    summary = {
        "schema_version": "videoespresso_qwen_eval_summary_v1",
        "run_config_sha256": run_config_sha,
        "manifest_sha256": manifest_sha,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "selected_rows": len(rows),
        "previously_completed_rows": len(existing_ids),
        "attempted_this_run": attempted,
        "completed_this_run": completed,
        "errors_this_run": errors,
        "total_output_rows": len(output_rows),
        "duplicate_output_ids": duplicate_output_ids,
        "missing_output_ids": missing_output_ids,
        "unexpected_output_ids": unexpected_output_ids,
        "unresolved_error_ids": unresolved_error_ids,
        "runtime_sec": time.time() - started,
        "success": (
            errors == 0
            and not duplicate_output_ids
            and not missing_output_ids
            and not unexpected_output_ids
            and not unresolved_error_ids
            and len(output_rows) == len(rows)
        ),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Image-grounded VideoEspresso semantic evaluation via a user-supplied API."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import mimetypes
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any


PROTOCOL = "videoespresso_multimodal_api_semantic_v1"
SYSTEM_PROMPT = """You are a strict, image-grounded semantic evaluator for open-ended video question answering.
Use the supplied core frames as the primary visual evidence. Score how closely MODEL OUTPUT matches the meaning and factual propositions of each CANDIDATE ANSWER on an integer scale from 0 to 100. Preserve distinctions in entities, roles, states, counts, temporal order, causality, contrast, and outcomes. Penalize claims contradicted by the images. Do not accept assumptions in the question as visual facts. Candidate IDs and judgment IDs are blinded and shuffled. Score every candidate independently. Return only one JSON object with judgment_id and scores. Each score must contain candidate_id, similarity, and a concise reason."""


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"non-object at {path}:{line_number}")
        rows.append(value)
    return rows


def read_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path) if path.suffix.lower() == ".json" else read_jsonl(path)
    if isinstance(payload, dict):
        payload = payload.get("data") or payload.get("rows")
    if not isinstance(payload, list):
        raise ValueError(f"expected row list: {path}")
    return payload


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_json_create(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def row_id(row: dict[str, Any]) -> str:
    raw = json.dumps(
        [row["video_path"], row["question"], row["answer"], row.get("options", []), row.get("correct_answer")],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha_bytes(raw.encode("utf-8"))


def correct_option_label(value: Any) -> str:
    match = re.search(r"[A-D]", str(value or "").upper())
    if not match:
        raise ValueError(f"invalid correct_answer: {value!r}")
    return match.group(0)


def option_label(value: Any) -> str:
    match = re.match(r"\s*\(?([A-D])\)?\s*[:.)-]", str(value or ""), flags=re.I)
    if not match:
        raise ValueError(f"invalid option label: {value!r}")
    return match.group(1).upper()


def option_text(value: Any) -> str:
    text = re.sub(r"^\s*\(?[A-D]\)?\s*[:.)-]\s*", "", str(value or ""), flags=re.I).strip()
    if not text:
        raise ValueError(f"empty option text: {value!r}")
    return text


def build_candidates(row: dict[str, Any], opaque_id: str) -> tuple[list[dict[str, Any]], str]:
    correct = correct_option_label(row["correct_answer"])
    options = list(row.get("options") or row.get("official_options") or [])
    distractors = [option_text(option) for option in options if option_label(option) != correct]
    if len(options) != 4 or len(distractors) != 3:
        raise ValueError(f"expected four options and three distractors for {opaque_id}")
    candidates = [{"kind": "reference", "source_index": None, "text": str(row["answer"]).strip()}]
    candidates.extend(
        {"kind": "distractor", "source_index": index, "text": text}
        for index, text in enumerate(distractors)
    )
    random.Random(int(sha_bytes(f"{PROTOCOL}|candidate-order|{opaque_id}".encode())[:16], 16)).shuffle(candidates)
    result = []
    reference_id = ""
    for index, candidate in enumerate(candidates):
        candidate_id = f"C{index}"
        result.append({**candidate, "candidate_id": candidate_id})
        if candidate["kind"] == "reference":
            reference_id = candidate_id
    return result, reference_id


def resolve_images(row: dict[str, Any], image_root: Path) -> list[Path]:
    values = row.get("core_frames_paths") or row.get("keyframes_path") or row.get("frame_paths") or []
    if not isinstance(values, list) or not values:
        raise ValueError(f"row has no core frames: {row.get('video_path')}")
    paths = []
    for value in values:
        raw = Path(str(value))
        path = raw if raw.is_absolute() else image_root.joinpath(*PurePosixPath(str(value)).parts)
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def validate_prediction_rows(rows, expected_ids, arm):
    ids = [str(row.get("id")) for row in rows]
    if ids != expected_ids or len(ids) != len(set(ids)):
        raise ValueError(f"{arm} predictions do not exactly match frozen manifest order")
    for row in rows:
        mode = row.get("mode") or (row.get("prompt") or {}).get("mode")
        allowed = {"answer", "direct_answer"} if arm == "base" else {"answer"}
        if mode not in allowed or not str(row.get("prediction") or "").strip():
            raise ValueError(f"invalid {arm} answer row {row.get('id')}")
    return {str(row["id"]): row for row in rows}


def build_jobs(manifest, base, route, image_root):
    jobs = []
    for row in manifest:
        rid = row_id(row)
        image_paths = resolve_images(row, image_root)
        for arm, source in (("base", base), ("route_a", route)):
            opaque = "J" + sha_bytes(f"{PROTOCOL}|{rid}|{arm}".encode())[:24]
            candidates, reference_id = build_candidates(row, opaque)
            jobs.append({
                "judgment_id": opaque,
                "row_id": rid,
                "arm": arm,
                "video_path": row["video_path"],
                "question": str(row["question"]).strip(),
                "prediction": str(source[rid]["prediction"]).strip(),
                "reference": str(row["answer"]).strip(),
                "reference_candidate_id": reference_id,
                "candidates": candidates,
                "image_paths": [str(path) for path in image_paths],
                "image_sha256": [sha_file(path) for path in image_paths],
                "task": row.get("task"),
            })
    random.Random(int(sha_bytes(f"{PROTOCOL}|job-order".encode())[:16], 16)).shuffle(jobs)
    return jobs


def image_data_uri(path: Path) -> str:
    media_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{media_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build_messages(job: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = "\n\n".join(f"{item['candidate_id']}:\n{item['text']}" for item in job["candidates"])
    prompt = (
        f"JUDGMENT ID: {job['judgment_id']}\nQUESTION:\n{job['question']}\n\n"
        f"MODEL OUTPUT:\n{job['prediction']}\n\nCANDIDATE ANSWERS:\n{candidates}\n\n"
        "Return exactly: {\"judgment_id\": \"...\", \"scores\": "
        "[{\"candidate_id\": \"C0\", \"similarity\": 0, \"reason\": \"...\"}, ...]}. "
        "Return C0, C1, C2, and C3 exactly once."
    )
    content = [{"type": "text", "text": prompt}]
    content.extend(
        {"type": "image_url", "image_url": {"url": image_data_uri(Path(path)), "detail": "high"}}
        for path in job["image_paths"]
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def api_endpoint(base_url: str) -> str:
    value = base_url.rstrip("/")
    return value if value.endswith("/chat/completions") else value + "/chat/completions"


def extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.I | re.S)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("API response JSON must be an object")
    return value


def response_text(payload: dict[str, Any]) -> str:
    content = payload["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    raise ValueError("unsupported API response content")


def validate_api_judgment(job, value):
    if value.get("judgment_id") != job["judgment_id"]:
        raise ValueError("judgment_id mismatch")
    scores = value.get("scores")
    expected = {item["candidate_id"] for item in job["candidates"]}
    if not isinstance(scores, list) or {item.get("candidate_id") for item in scores if isinstance(item, dict)} != expected:
        raise ValueError("candidate score coverage mismatch")
    normalized = []
    for score in scores:
        similarity = score.get("similarity")
        reason = str(score.get("reason", "")).strip()
        if isinstance(similarity, bool) or not isinstance(similarity, int) or not 0 <= similarity <= 100 or not reason:
            raise ValueError("invalid candidate score")
        normalized.append({"candidate_id": score["candidate_id"], "similarity": similarity, "reason": reason})
    return sorted(normalized, key=lambda item: item["candidate_id"])


def request_judgment(job, args, api_key):
    body = {
        "model": args.api_model,
        "messages": build_messages(job),
        "temperature": 0,
        "max_tokens": args.max_tokens,
    }
    encoded = canonical_bytes(body)
    last_error = None
    for attempt in range(args.retries + 1):
        request = urllib.request.Request(
            api_endpoint(args.api_base_url),
            data=encoded,
            method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
                scores = validate_api_judgment(job, extract_json(response_text(payload)))
                return scores, {
                    "request_id": payload.get("id"),
                    "usage": payload.get("usage"),
                    "request_sha256": sha_bytes(encoded),
                    "attempts": attempt + 1,
                }
        except (OSError, KeyError, ValueError, json.JSONDecodeError, urllib.error.HTTPError) as exc:
            last_error = exc
            if attempt < args.retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"API judgment failed for {job['judgment_id']}: {last_error}")


def verdict(reference, distractors, threshold):
    maximum = max(distractors)
    threshold_pass = reference >= threshold
    distractor_pass = maximum <= reference
    correct = threshold_pass and distractor_pass
    if correct:
        failure = None
    elif not threshold_pass and not distractor_pass:
        failure = "below_threshold_and_distractor_higher"
    elif not threshold_pass:
        failure = "below_threshold"
    else:
        failure = "distractor_higher"
    return {
        "correct": correct,
        "threshold": threshold,
        "threshold_pass": threshold_pass,
        "distractor_pass": distractor_pass,
        "reference_score": reference,
        "max_distractor_score": maximum,
        "reference_margin": reference - maximum,
        "failure_reason": failure,
    }


def summarize(rows):
    result = {}
    for arm in ("base", "route_a"):
        values = [row for row in rows if row["arm"] == arm]
        result[arm] = {
            "rows": len(values),
            "correct": sum(bool(row["correct"]) for row in values),
            "accuracy": statistics.mean(float(row["correct"]) for row in values),
            "mean_reference_score": statistics.mean(float(row["reference_score"]) for row in values),
        }
    paired = {}
    for row in rows:
        paired.setdefault(row["row_id"], {})[row["arm"]] = row
    deltas = [int(arms["route_a"]["correct"]) - int(arms["base"]["correct"]) for arms in paired.values()]
    result["paired"] = {
        "rows": len(paired),
        "route_a_wins": sum(value > 0 for value in deltas),
        "route_a_losses": sum(value < 0 for value in deltas),
        "ties": sum(value == 0 for value in deltas),
        "accuracy_delta": result["route_a"]["accuracy"] - result["base"]["accuracy"],
    }
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--base-answers", type=Path, required=True)
    parser.add_argument("--route-a-answers", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--api-base-url", required=True)
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--api-model", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--threshold", type=float, default=80.0)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.api_base_url.startswith(("https://", "http://")):
        raise ValueError("api-base-url must be an HTTP(S) URL")
    if not args.api_key_env.strip() or not args.api_model.strip():
        raise ValueError("api-key-env and api-model must be filled by the user")
    if args.workers < 1 or args.timeout < 1 or args.retries < 0 or args.max_tokens < 1:
        raise ValueError("invalid API runtime settings")
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run_passed",
            "protocol": PROTOCOL,
            "api_endpoint": api_endpoint(args.api_base_url),
            "api_key_env": args.api_key_env,
            "api_model": args.api_model,
            "multimodal": True,
        }, sort_keys=True))
        return 0
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise ValueError(f"API key environment variable is empty: {args.api_key_env}")
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    manifest = read_rows(args.manifest)
    if args.expected_rows is not None and len(manifest) != args.expected_rows:
        raise ValueError(f"expected {args.expected_rows} rows, got {len(manifest)}")
    expected_ids = [row_id(row) for row in manifest]
    base = validate_prediction_rows(read_jsonl(args.base_answers), expected_ids, "base")
    route = validate_prediction_rows(read_jsonl(args.route_a_answers), expected_ids, "route_a")
    jobs = build_jobs(manifest, base, route, args.image_root)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(request_judgment, job, args, api_key): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            results[job["judgment_id"]] = future.result()
            print(json.dumps({"judgment_id": job["judgment_id"], "status": "completed"}), flush=True)
    judgments = []
    for job in sorted(jobs, key=lambda item: (item["row_id"], item["arm"])):
        scores, api_audit = results[job["judgment_id"]]
        by_id = {item["candidate_id"]: item for item in scores}
        reference_score = float(by_id[job["reference_candidate_id"]]["similarity"])
        distractors = [float(item["similarity"]) for candidate_id, item in by_id.items() if candidate_id != job["reference_candidate_id"]]
        judgments.append({
            "protocol": PROTOCOL,
            "judge_model": args.api_model,
            **job,
            "scores": scores,
            "api_audit": api_audit,
            **verdict(reference_score, distractors, args.threshold),
        })
    args.output_root.mkdir(parents=True)
    judgments_path = args.output_root / "judgments.jsonl"
    atomic_write(judgments_path, b"".join(canonical_bytes(row) + b"\n" for row in judgments))
    metadata = {
        "protocol": PROTOCOL,
        "judge_model": args.api_model,
        "api_base_url": args.api_base_url,
        "api_key_env": args.api_key_env,
        "api_key_stored": False,
        "multimodal": True,
        "image_root": str(args.image_root),
        "manifest": str(args.manifest),
        "manifest_sha256": sha_file(args.manifest),
        "base_answers_sha256": sha_file(args.base_answers),
        "route_a_answers_sha256": sha_file(args.route_a_answers),
        "rows_per_arm": len(manifest),
        "judgments": len(judgments),
        "threshold": args.threshold,
    }
    write_json_create(args.output_root / "metadata.json", metadata)
    summary = {
        "protocol": PROTOCOL,
        "judge_model": args.api_model,
        "judgments_sha256": sha_file(judgments_path),
        "results": summarize(judgments),
    }
    write_json_create(args.output_root / "summary.json", summary)
    print(json.dumps(summary["results"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

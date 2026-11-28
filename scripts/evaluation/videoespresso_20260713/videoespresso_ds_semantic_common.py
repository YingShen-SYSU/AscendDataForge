from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib import request
from urllib.error import HTTPError, URLError


MODEL_NAME = "deepseek-v4-flash"
PROTOCOL_VERSION = "videoespresso_ds_semantic_v1"
STAGE_B_MIN_TOKEN_FRACTION = 0.5
DEFAULT_CONFIG_PATH = "/data/wenjt/vid-ops/config/deepseek_v4_flash.env"


def minimum_allowed_option_tokens(longest_option_tokens: int) -> int:
    if longest_option_tokens < 1:
        raise ValueError("longest_option_tokens must be positive")
    return max(1, math.floor(longest_option_tokens * STAGE_B_MIN_TOKEN_FRACTION))


def stage_b_length_balance_contract() -> dict[str, Any]:
    return {
        "fraction": STAGE_B_MIN_TOKEN_FRACTION,
        "minimum_allowed_token_formula": (
            "max(1, floor(longest_option_tokens * fraction))"
        ),
        "strict_minimum_ratio_guarantee": False,
    }


DISTRACTOR_CANDIDATE_SYSTEM_PROMPT = """You perform Stage A of a two-stage VideoEspresso-inspired distractor construction process for open-ended video question answering.
Return strict JSON only. Create exactly three candidate distractors. Every distractor must be contextually relevant to the question, follow a similar linguistic structure and level of detail as the correct reference answer, and contain a distinct factual inaccuracy. The three inaccuracies must differ from one another and may alter an entity, role, state, count, temporal order, cause, contrast, or outcome.
Never copy the reference answer. Do not make a distractor absurd, generic, off-topic, or incorrect only because hedging was added or removed. Stage B will jointly length-standardize the correct answer and all three distractors, so prioritize plausible, factual contrasts in this stage.
The first character of the response must be { and the last character must be }. Provide no analysis, self-correction, or commentary. Each decisive_factual_error must be a single-line short plain phrase of at most 12 words, without quotation marks.
The text field itself must contain the stated factual change; never copy the correct reference into text and change only the error label. Use three different edit targets in order: (1) an initial entity or state, (2) a later entity or state, and (3) the transition, cause, or outcome."""


DISTRACTOR_STANDARDIZATION_SYSTEM_PROMPT = """You perform Stage B of a two-stage VideoEspresso-inspired distractor construction process for open-ended video question answering.
Return strict JSON only. Jointly rewrite the correct reference and all three candidate distractors into four length-balanced answer options with similar linguistic structure and comparable detail. Preserve every factual proposition and the meaning of the correct reference. Preserve the distinct decisive factual inaccuracy assigned to each distractor; never repair a distractor or introduce a new error. Keep the original candidate order.
The result must contain exactly one standardized_reference and exactly three standardized_distractor texts. Return only option texts; the program will carry forward the immutable Stage-A factual-error labels. Do not mention which option is correct in any option text."""


DISTRACTOR_REPAIR_SYSTEM_PROMPT = """You repair one failed VideoEspresso-inspired distractor candidate.
Return strict JSON only with exactly one text field. Rewrite the complete correct reference answer so the text itself contains the supplied intended false fact. Keep similar linguistic structure and detail, but the rewritten text must not remain semantically identical to the reference. Do not explain the edit, mention correctness, or return an error label. The first character must be { and the last character must be }."""


# Compatibility alias for existing callers; candidate generation is now explicitly Stage A.
DISTRACTOR_SYSTEM_PROMPT = DISTRACTOR_CANDIDATE_SYSTEM_PROMPT


DISTRACTOR_CANDIDATE_USER_TEMPLATE = """QUESTION:
{question}

CORRECT REFERENCE ANSWER:
{reference}

TASK CATEGORY:
{task}

Return exactly this schema:
{{
  "distractors": [
    {{"text": "...", "decisive_factual_error": "..."}},
    {{"text": "...", "decisive_factual_error": "..."}},
    {{"text": "...", "decisive_factual_error": "..."}}
  ]
}}"""


DISTRACTOR_STANDARDIZATION_USER_TEMPLATE = """QUESTION:
{question}

ORIGINAL CORRECT REFERENCE (preserve its meaning):
{reference}

STAGE-A DISTRACTORS (preserve order and each stated factual error):
{distractors_json}

Jointly rewrite all four options so that their token lengths are balanced.
Return exactly this schema:
{{
  "standardized_reference": "...",
  "standardized_distractors": [
    {{"text": "..."}},
    {{"text": "..."}},
    {{"text": "..."}}
  ]
}}"""


DISTRACTOR_REPAIR_USER_TEMPLATE = """QUESTION:
{question}

CORRECT REFERENCE ANSWER:
{reference}

INTENDED FALSE FACT TO MATERIALIZE IN THE TEXT:
{error_spec}

Return exactly this schema:
{{"text": "..."}}"""


JUDGE_SYSTEM_PROMPT = """You are a strict semantic-entailment evaluator for open-ended video question answering.
Score how completely the MODEL OUTPUT states the meaning and factual propositions of each CANDIDATE ANSWER on an integer scale from 0 to 100. Score every candidate independently. Preserve distinctions in entities, roles, states, counts, temporal order, causality, contrast, and outcomes. Lexical or topic overlap is not semantic equivalence.

Use this calibration literally:
- 0-39: only topic/entity overlap, irrelevant content, or a decisive contradiction.
- 40-59: one material proposition matches but most of the candidate is missing.
- 60-79: most propositions match, but at least one required relation, contrast, temporal step, cause, role, or outcome is missing or altered.
- 80-89: all material propositions and required relations match; only non-material detail may be omitted.
- 90-100: fully equivalent or a faithful paraphrase with no material omission.

A vague label, theme word, or single object name cannot receive 80 merely because it appears in a longer candidate. In every reason, name both the matched proposition and any missing proposition; never justify a score using generic phrases such as 'related', 'similar', or 'captures the idea'.
Candidate IDs are deliberately blinded and shuffled; do not infer that any position is privileged. Return strict JSON only with one score and one concise reason for every candidate ID."""


@dataclass(frozen=True)
class APIConfig:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: int
    max_concurrency: int
    config_path: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def prompt_sha256(system_prompt: str) -> str:
    return sha256_bytes(system_prompt.encode("utf-8"))


def prompt_bundle_sha256(system_prompt: str, user_prompt: str) -> str:
    """Hash the complete messages sent for one model call."""
    return sha256_bytes(canonical_json_bytes({"system": system_prompt, "user": user_prompt}))


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def token_count(value: Any) -> int:
    return len(normalize_text(value).split())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _strip_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_api_config(
    path: str = DEFAULT_CONFIG_PATH,
    *,
    expected_model: str | None = MODEL_NAME,
) -> APIConfig:
    values: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = _strip_env_value(value)
    for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_TIMEOUT_SECONDS", "OPENAI_MAX_CONCURRENCY"):
        if os.environ.get(key):
            values[key] = os.environ[key]
    missing = [key for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL") if not values.get(key)]
    if missing:
        raise ValueError(f"Missing API config fields: {missing}")
    if expected_model is not None and values["OPENAI_MODEL"] != expected_model:
        raise ValueError(
            f"Expected OPENAI_MODEL={expected_model}, got {values['OPENAI_MODEL']!r}"
        )
    return APIConfig(
        base_url=values["OPENAI_BASE_URL"].rstrip("/"),
        api_key=values["OPENAI_API_KEY"],
        model=values["OPENAI_MODEL"],
        timeout_seconds=int(values.get("OPENAI_TIMEOUT_SECONDS") or 120),
        max_concurrency=int(values.get("OPENAI_MAX_CONCURRENCY") or 2),
        config_path=path,
    )


def build_chat_request_payload(
    *,
    model: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
    }
    if model.casefold().startswith("deepseek"):
        payload["thinking"] = {"type": "disabled"}
    return payload


class ChatClient:
    def __init__(self, config: APIConfig):
        self.config = config

    def chat_raw(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        payload = build_chat_request_payload(
            model=self.config.model,
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        url = self.config.base_url
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        req = request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.config.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"LLM API request failed: {exc.reason}") from exc
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("LLM API response has no choices")
        choice = choices[0]
        content = (choice.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"LLM API returned empty content; finish_reason={choice.get('finish_reason')!r}")
        usage = body.get("usage") or {}
        meta = {
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
            "response_id": body.get("id"),
            "created": body.get("created"),
        }
        if "thinking" in payload:
            meta["thinking"] = payload["thinking"]
        return content, meta

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        content, meta = self.chat_raw(
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed = parse_json_payload(content)
        return parsed, meta


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        value[key] = item
    return value


def _reject_non_finite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON number is not allowed: {token}")


def _strict_json_loads(content: str) -> Any:
    return json.loads(
        content,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_non_finite_json,
    )


def is_strict_json_object(content: str) -> bool:
    try:
        value = _strict_json_loads(content.strip())
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    return isinstance(value, dict)


def _balanced_object_candidates(content: str) -> list[str]:
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, character in enumerate(content):
        if start is None:
            if character == "{":
                start = index
                depth = 1
                in_string = False
                escaped = False
            continue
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
                candidates.append(content[start : index + 1])
                start = None
    return candidates


def parse_json_payload(content: str) -> dict[str, Any]:
    candidate = content.strip()
    try:
        value = _strict_json_loads(candidate)
    except (ValueError, json.JSONDecodeError):
        value = None
    else:
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object response")
        return value

    recovered: list[dict[str, Any]] = []
    for object_text in _balanced_object_candidates(candidate):
        try:
            value = _strict_json_loads(object_text)
        except (ValueError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            recovered.append(value)
    if len(recovered) > 1:
        raise ValueError("Response contains multiple JSON objects")
    if not recovered:
        raise ValueError("Response does not contain a valid JSON object")
    return recovered[0]


def build_distractor_candidate_user_prompt(
    row: dict[str, Any], retry_error: str | None = None
) -> str:
    prompt = DISTRACTOR_CANDIDATE_USER_TEMPLATE.format(
        question=row["question"],
        reference=row["answer"],
        task=row.get("task"),
    )
    if retry_error:
        prompt += (
            f"\n\nPREVIOUS OUTPUT FAILED VALIDATION:\n{retry_error}"
            "\nRegenerate all three distractors from scratch. Do not reuse the failed "
            "distractor set. Do not merely change the error labels: apply each stated "
            "factual change inside its text field. Return one strict JSON object only."
        )
    return prompt


def build_distractor_standardization_user_prompt(
    row: dict[str, Any],
    candidates: list[dict[str, str]],
    retry_error: str | None = None,
) -> str:
    prompt = DISTRACTOR_STANDARDIZATION_USER_TEMPLATE.format(
        question=row["question"],
        reference=row["answer"],
        distractors_json=json.dumps(candidates, ensure_ascii=False, indent=2),
    )
    if retry_error:
        prompt += (
            f"\n\nPREVIOUS OUTPUT FAILED VALIDATION:\n{retry_error}"
            "\nJointly rewrite all four options again."
        )
    return prompt


def build_distractor_repair_user_prompt(
    row: dict[str, Any], error_spec: str, retry_error: str | None = None
) -> str:
    prompt = DISTRACTOR_REPAIR_USER_TEMPLATE.format(
        question=row["question"],
        reference=row["answer"],
        error_spec=error_spec,
    )
    if retry_error:
        prompt += (
            f"\n\nPREVIOUS OUTPUT FAILED VALIDATION:\n{retry_error}"
            "\nRewrite again and apply the intended false fact inside the text field."
        )
    return prompt


def build_distractor_user_prompt(row: dict[str, Any], retry_error: str | None = None) -> str:
    """Backward-compatible name for the Stage-A prompt."""
    return build_distractor_candidate_user_prompt(row, retry_error)


def collect_individually_valid_distractor_candidates(
    payload: dict[str, Any], reference: str
) -> tuple[list[dict[str, str]], list[str]]:
    if set(payload) != {"distractors"}:
        raise ValueError("candidate response must contain exactly the 'distractors' field")
    raw_items = payload.get("distractors")
    if not isinstance(raw_items, list) or len(raw_items) != 3:
        raise ValueError("distractors must be a list of exactly three items")
    result: list[dict[str, str]] = []
    normalized: list[str] = []
    normalized_errors: list[str] = []
    reference_norm = normalize_text(reference)
    issues: list[str] = []
    for index, item in enumerate(raw_items):
        try:
            if not isinstance(item, dict):
                raise ValueError(f"distractor {index} must be an object")
            if set(item) != {"text", "decisive_factual_error"}:
                raise ValueError(
                    f"distractor {index} must contain exactly text and decisive_factual_error"
                )
            text = str(item.get("text") or "").strip()
            error = str(item.get("decisive_factual_error") or "").strip()
            if not text or not error:
                raise ValueError(f"distractor {index} requires text and decisive_factual_error")
            if '"' in error or "\n" in error or token_count(error) > 12:
                raise ValueError(
                    f"distractor {index} decisive_factual_error must be a single-line "
                    "short plain phrase of at most 12 words without quotation marks"
                )
            text_norm = normalize_text(text)
            if text_norm == reference_norm:
                raise ValueError(f"distractor {index} equals the reference")
            if text_norm in normalized:
                raise ValueError(f"distractor {index} duplicates another distractor")
            error_norm = normalize_text(error)
            if error_norm in normalized_errors:
                raise ValueError(
                    f"distractor {index} duplicates another decisive factual error"
                )
        except ValueError as exc:
            issues.append(str(exc))
            continue
        normalized.append(text_norm)
        normalized_errors.append(error_norm)
        result.append({"text": text, "decisive_factual_error": error})
    return result, issues


def validate_distractor_candidates(
    payload: dict[str, Any], reference: str
) -> list[dict[str, str]]:
    result, issues = collect_individually_valid_distractor_candidates(payload, reference)
    if issues:
        raise ValueError(issues[0])
    if len(result) != 3:
        raise ValueError("distractors must contain exactly three individually valid items")
    return result


def validate_distractors(payload: dict[str, Any], reference: str) -> list[dict[str, str]]:
    """Backward-compatible validator for Stage-A candidates."""
    return validate_distractor_candidates(payload, reference)


def validate_standardized_options(
    payload: dict[str, Any],
    original_reference: str,
    candidates: list[dict[str, str]],
) -> dict[str, Any]:
    expected_fields = {"standardized_reference", "standardized_distractors"}
    if set(payload) != expected_fields:
        raise ValueError(
            "standardization response must contain exactly standardized_reference and "
            "standardized_distractors"
        )
    if not normalize_text(original_reference):
        raise ValueError("original reference must be non-empty")
    if len(candidates) != 3:
        raise ValueError("standardization requires exactly three Stage-A candidates")

    standardized_reference = str(payload.get("standardized_reference") or "").strip()
    if not standardized_reference:
        raise ValueError("standardized_reference must be non-empty")
    raw_distractors = payload.get("standardized_distractors")
    if not isinstance(raw_distractors, list) or len(raw_distractors) != 3:
        raise ValueError("standardized_distractors must contain exactly three items")

    result_distractors: list[dict[str, str]] = []
    normalized_options = [normalize_text(standardized_reference)]
    for index, item in enumerate(raw_distractors):
        if not isinstance(item, dict) or set(item) != {"text"}:
            raise ValueError(f"standardized distractor {index} must contain exactly text")
        text = str(item.get("text") or "").strip()
        if not text:
            raise ValueError(f"standardized distractor {index} has an empty text")
        text_norm = normalize_text(text)
        if text_norm in normalized_options:
            raise ValueError(f"standardized distractor {index} duplicates another option")
        normalized_options.append(text_norm)
        result_distractors.append(
            {
                "text": text,
                "decisive_factual_error": candidates[index]["decisive_factual_error"],
            }
        )

    counts = [token_count(standardized_reference)] + [
        token_count(item["text"]) for item in result_distractors
    ]
    minimum_allowed = minimum_allowed_option_tokens(max(counts))
    if min(counts) < minimum_allowed:
        raise ValueError(
            f"standardized options are not length-balanced: counts={counts}, "
            f"minimum allowed token count={minimum_allowed}"
        )
    return {
        "standardized_reference": standardized_reference,
        "distractors": result_distractors,
        "token_counts": counts,
    }


def blinded_candidates(
    *, row_id: str, prediction_sha256: str, reference: str, distractors: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], str]:
    candidates = [{"kind": "reference", "source_index": None, "text": reference}]
    candidates.extend(
        {"kind": "distractor", "source_index": index, "text": item["text"]}
        for index, item in enumerate(distractors)
    )
    seed_hex = sha256_bytes(f"{PROTOCOL_VERSION}|{row_id}|{prediction_sha256}".encode("utf-8"))
    rng = random.Random(int(seed_hex[:16], 16))
    rng.shuffle(candidates)
    blinded: list[dict[str, Any]] = []
    reference_id = ""
    for index, candidate in enumerate(candidates):
        candidate_id = f"C{index}"
        enriched = {**candidate, "candidate_id": candidate_id}
        blinded.append(enriched)
        if candidate["kind"] == "reference":
            reference_id = candidate_id
    return blinded, reference_id


def build_judge_user_prompt(question: str, prediction: str, candidates: list[dict[str, Any]], retry_error: str | None = None) -> str:
    candidate_text = "\n\n".join(
        f"{candidate['candidate_id']}:\n{candidate['text']}" for candidate in candidates
    )
    ids = [candidate["candidate_id"] for candidate in candidates]
    prompt = f"""QUESTION:
{question}

MODEL OUTPUT:
{prediction}

CANDIDATE ANSWERS:
{candidate_text}

Return exactly this schema, with all and only candidate IDs {ids}:
{{
  "scores": [
    {{"candidate_id": "C0", "similarity": 0, "reason": "..."}},
    {{"candidate_id": "C1", "similarity": 0, "reason": "..."}},
    {{"candidate_id": "C2", "similarity": 0, "reason": "..."}},
    {{"candidate_id": "C3", "similarity": 0, "reason": "..."}}
  ]
}}"""
    if retry_error:
        prompt += f"\n\nPREVIOUS OUTPUT FAILED VALIDATION:\n{retry_error}\nRescore all four candidates."
    return prompt


def validate_scores(payload: dict[str, Any], candidate_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    if set(payload) != {"scores"}:
        raise ValueError("judge response must contain exactly the 'scores' field")
    expected_list = list(candidate_ids)
    expected = set(expected_list)
    if len(expected) != len(expected_list) or not all(isinstance(item, str) and item for item in expected_list):
        raise ValueError("candidate_ids must be unique non-empty strings")
    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(expected):
        raise ValueError(f"scores must contain exactly {len(expected)} items")
    result: dict[str, dict[str, Any]] = {}
    for item in raw_scores:
        if not isinstance(item, dict):
            raise ValueError("each score must be an object")
        if set(item) != {"candidate_id", "similarity", "reason"}:
            raise ValueError("each score must contain exactly candidate_id, similarity, and reason")
        candidate_id = item["candidate_id"]
        if not isinstance(candidate_id, str):
            raise ValueError("candidate_id must be a string")
        if candidate_id not in expected or candidate_id in result:
            raise ValueError(f"invalid or duplicate candidate_id {candidate_id!r}")
        similarity = item.get("similarity")
        if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
            raise ValueError(f"similarity for {candidate_id} must be numeric")
        similarity_value = float(similarity)
        if not math.isfinite(similarity_value) or not 0 <= similarity_value <= 100:
            raise ValueError(f"similarity for {candidate_id} out of range: {similarity_value}")
        reason_raw = item.get("reason")
        if not isinstance(reason_raw, str):
            raise ValueError(f"reason for {candidate_id} must be a string")
        reason = reason_raw.strip()
        if not reason:
            raise ValueError(f"reason for {candidate_id} is empty")
        result[candidate_id] = {"similarity": similarity_value, "reason": reason}
    if set(result) != expected:
        raise ValueError(f"score IDs do not match candidates: {sorted(result)} != {sorted(expected)}")
    return result


def validate_information_coverage_scores(
    prediction: str,
    candidates: Iterable[dict[str, Any]],
    scores: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Cap impossible high scores for topic-only one- or two-token outputs."""
    calibrated = {candidate_id: dict(score) for candidate_id, score in scores.items()}
    prediction_tokens = token_count(prediction)
    if prediction_tokens > 2:
        return calibrated
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        candidate_tokens = token_count(candidate.get("text"))
        similarity = float(calibrated[candidate_id]["similarity"])
        if candidate_tokens >= 12 and similarity >= 80:
            calibrated[candidate_id] = {
                "similarity": 59.0,
                "reason": (
                    "[information_coverage_cap] One- or two-token output cannot cover "
                    f"all material propositions in a {candidate_tokens}-token candidate; "
                    f"raw judge score was {similarity:g}."
                ),
            }
    return calibrated


def semantic_verdict(reference_score: float, distractor_scores: Iterable[float], threshold: float = 80.0) -> dict[str, Any]:
    distractor_values = list(distractor_scores)
    max_distractor = max(distractor_values)
    threshold_pass = reference_score >= threshold
    distractor_pass = max_distractor <= reference_score
    correct = threshold_pass and distractor_pass
    if correct:
        failure_reason = None
    elif not threshold_pass and not distractor_pass:
        failure_reason = "below_threshold_and_distractor_higher"
    elif not threshold_pass:
        failure_reason = "below_threshold"
    else:
        failure_reason = "distractor_higher"
    return {
        "correct": correct,
        "threshold": threshold,
        "threshold_pass": threshold_pass,
        "distractor_pass": distractor_pass,
        "reference_score": reference_score,
        "max_distractor_score": max_distractor,
        "reference_margin": reference_score - max_distractor,
        "failure_reason": failure_reason,
    }


def call_with_retries(callable_fn, *, retries: int, base_delay_seconds: float = 2.0):
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return callable_fn(attempt, last_error)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == retries:
                break
            time.sleep(base_delay_seconds * attempt)
    assert last_error is not None
    raise last_error

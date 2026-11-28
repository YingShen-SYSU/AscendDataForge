from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SEED = 20260621
REQUIRED_FILES = (
    "knowledge_reasoning_vqa_merged.jsonl",
    "image_manifest.jsonl",
    "phase4_smoke_summary.json",
)
BIOGEOGRAPHY_PROPERTIES = {"P9714", "P183", "P2341", "P5588"}
GEOGRAPHY_CONTAINER_PROPERTIES = {"P17", "P30", "P131"}
WEAK_HOST_CHAIN_FINAL_PROPERTIES = {"P9714", "P366", "P1672", "P279"}
AMBIGUOUS_GEOGRAPHY_ANSWER_RE = re.compile(
    r"\b("
    r"empire|dynasty|government|occupation|viceroyalty|"
    r"european union|republic of china|kingdom of|"
    r"british raj|french algeria|yugoslavia|czechoslovakia|"
    r"soviet union|ottoman"
    r")\b",
    re.IGNORECASE,
)
QUESTION_REWRITES = (
    (
        "Which parent taxon contains ",
        "Which parent taxon is recorded for ",
    ),
    (
        "What host is associated with ",
        "Which host organism is recorded for ",
    ),
    (
        "What color is associated with ",
        "What color is recorded for ",
    ),
    (
        "What characteristic is associated with ",
        "What characteristic is recorded for ",
    ),
    (
        "Which hardiness zone is recorded for ",
        "Which plant hardiness zone is recorded for ",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample and validate materialized train_mini ReasoningVQA rows."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split", default="train_mini")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_output_dir(
        args.output_dir,
        sample_size=args.sample_size,
        seed=args.seed,
        split=args.split,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


def validate_output_dir(
    output_dir: Path,
    *,
    sample_size: int = 200,
    seed: int = DEFAULT_SEED,
    split: str = "train_mini",
) -> dict[str, Any]:
    if sample_size < 1:
        raise ValueError("sample_size must be positive.")
    output_dir = output_dir.expanduser()
    issue_counts: Counter[str] = Counter()
    missing_files = [
        name for name in (*REQUIRED_FILES, f"{split}.jsonl") if not (output_dir / name).is_file()
    ]
    for _name in missing_files:
        issue_counts["required_file_missing"] += 1
    if missing_files:
        report = build_report(
            output_dir=output_dir,
            sample_size=0,
            seed=seed,
            total_rows=0,
            qa_rows=0,
            manifest_rows=0,
            summary={},
            issue_counts=issue_counts,
            row_issues=[],
            distributions={},
            missing_files=missing_files,
        )
        write_quality_artifacts(output_dir, sample_size, [], report)
        return report

    merged_rows = read_jsonl(output_dir / "knowledge_reasoning_vqa_merged.jsonl")
    qa_rows = read_jsonl(output_dir / f"{split}.jsonl")
    manifest_rows = read_jsonl(output_dir / "image_manifest.jsonl")
    summary = read_json(output_dir / "phase4_smoke_summary.json")
    manifest_by_qid = {
        row.get("question_id"): row
        for row in manifest_rows
        if row.get("question_id") is not None
    }

    if len(merged_rows) < sample_size:
        issue_counts["insufficient_rows_for_sample"] += 1
    summary_counts = summary.get("counts") or {}
    if summary_counts.get("qa_rows") != len(merged_rows):
        issue_counts["summary_row_count_mismatch"] += 1
    if len(qa_rows) != len(merged_rows):
        issue_counts["qa_row_count_mismatch"] += 1
    if len(manifest_rows) != len(merged_rows):
        issue_counts["manifest_row_count_mismatch"] += 1
    image_binding = summary.get("image_binding") or {}
    if int(image_binding.get("missing_images") or 0) != 0:
        issue_counts["summary_reports_missing_images"] += 1

    sampled_rows = sample_rows(merged_rows, min(sample_size, len(merged_rows)), seed)
    row_issues = []
    for row in sampled_rows:
        issues = validate_row(row, manifest_by_qid)
        if issues:
            row_issues.append(
                {
                    "question_id": row.get("question_id"),
                    "issues": issues,
                    "question": row.get("question"),
                    "program_answer": row.get("program_answer"),
                    "image_path": row.get("image_path"),
                }
            )
            issue_counts.update(issues)

    report = build_report(
        output_dir=output_dir,
        sample_size=len(sampled_rows),
        seed=seed,
        total_rows=len(merged_rows),
        qa_rows=len(qa_rows),
        manifest_rows=len(manifest_rows),
        summary=summary,
        issue_counts=issue_counts,
        row_issues=row_issues,
        distributions=sample_distributions(sampled_rows),
        missing_files=[],
    )
    write_quality_artifacts(output_dir, sample_size, sampled_rows, report)
    return report


def validate_row(
    row: dict[str, Any],
    manifest_by_qid: dict[Any, dict[str, Any]],
) -> list[str]:
    issues: list[str] = []
    question = str(row.get("question") or "").strip()
    answers = row.get("answers")
    correct = row.get("correct")
    program_answer = str(row.get("program_answer") or "").strip()
    if len(question) < 10:
        issues.append("question_too_short")
    if re.search(r"\{[^}]+\}", question):
        issues.append("question_has_template_placeholder")
    if not isinstance(answers, list) or len(answers) != 4:
        issues.append("answers_not_four")
    if not isinstance(correct, list) or len(correct) != 4:
        issues.append("correct_not_four")
    if isinstance(correct, list) and sum(1 for item in correct if item == 1) != 1:
        issues.append("correct_not_unique")
    if isinstance(answers, list):
        normalized_answers = [normalize_text(answer) for answer in answers]
        if len(set(normalized_answers)) != len(normalized_answers):
            issues.append("answers_not_unique")
        if any(re.fullmatch(r"Q\d+", str(answer).strip()) for answer in answers):
            issues.append("qid_like_answer")
    if (
        isinstance(answers, list)
        and isinstance(correct, list)
        and len(answers) == len(correct)
        and sum(1 for item in correct if item == 1) == 1
    ):
        selected_answer = str(answers[correct.index(1)]).strip()
        if program_answer and selected_answer != program_answer:
            issues.append("program_answer_not_correct_choice")
        issues.extend(semantic_quality_issues(row))
    if re.fullmatch(r"Q\d+", program_answer):
        issues.append("qid_like_program_answer")

    image_path = Path(str(row.get("image_path") or ""))
    if not image_path.is_file() or image_path.stat().st_size <= 0:
        issues.append("image_file_missing")
    manifest = manifest_by_qid.get(row.get("question_id"))
    if manifest is None:
        issues.append("manifest_row_missing")
    elif str(manifest.get("image_path") or "") != str(row.get("image_path") or ""):
        issues.append("manifest_image_path_mismatch")

    evidence_refs = row.get("evidence_refs") or {}
    kg_evidence = evidence_refs.get("kg") or {}
    kg_path = evidence_refs.get("kg_path") or kg_evidence.get("path")
    property_route = (
        evidence_refs.get("kg_property_route")
        or kg_evidence.get("property_route")
        or (row.get("difficulty") or {}).get("property_route")
    )
    if not kg_path:
        issues.append("kg_path_missing")
    if not property_route:
        issues.append("property_route_missing")
    elif int(row.get("hop") or 0) != len(property_route):
        issues.append("hop_route_length_mismatch")

    if row.get("route_verified") is not True:
        issues.append("route_not_verified")
    if row.get("audit_status") != "auto_pass":
        issues.append("audit_status_not_auto_pass")
    quality_scores = row.get("quality_scores") or {}
    if float(quality_scores.get("generation_success") or 0.0) < 1.0:
        issues.append("generation_success_not_one")
    if float(quality_scores.get("route_verified") or 0.0) < 1.0:
        issues.append("quality_route_not_verified")
    if int(quality_scores.get("hard_negative_count") or 0) < 3:
        issues.append("not_enough_hard_negatives")
    for field in ("qa_units", "reasoning_units", "qae_triplets"):
        if not row.get(field):
            issues.append(f"{field}_missing")
    if 8 not in set(row.get("categories") or []):
        issues.append("knowledge_category_missing")
    return issues


def sample_rows(rows: list[dict[str, Any]], sample_size: int, seed: int) -> list[dict[str, Any]]:
    if sample_size >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), sample_size))
    return [rows[index] for index in indices]


def sample_distributions(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        "hop": dict(Counter(str(row.get("hop")) for row in rows).most_common()),
        "property_id": dict(Counter(str(row.get("property_id")) for row in rows).most_common()),
        "negative_strategy": dict(
            Counter(str((row.get("difficulty") or {}).get("negative_strategy")) for row in rows).most_common()
        ),
    }


def build_report(
    *,
    output_dir: Path,
    sample_size: int,
    seed: int,
    total_rows: int,
    qa_rows: int,
    manifest_rows: int,
    summary: dict[str, Any],
    issue_counts: Counter[str],
    row_issues: list[dict[str, Any]],
    distributions: dict[str, dict[str, int]],
    missing_files: list[str],
) -> dict[str, Any]:
    return {
        "status": "pass" if not issue_counts else "fail",
        "output_dir": str(output_dir),
        "sample_size": sample_size,
        "seed": seed,
        "total_rows": total_rows,
        "qa_rows": qa_rows,
        "manifest_rows": manifest_rows,
        "summary_qa_rows": (summary.get("counts") or {}).get("qa_rows"),
        "image_binding": summary.get("image_binding") or {},
        "issue_counts": dict(issue_counts),
        "row_issues_sample": row_issues[:50],
        "row_issue_total": len(row_issues),
        "distributions": distributions,
        "missing_files": missing_files,
    }


def write_quality_artifacts(
    output_dir: Path,
    requested_sample_size: int,
    sampled_rows: list[dict[str, Any]],
    report: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / f"quality_sample_{requested_sample_size}.jsonl", sampled_rows)
    write_json(output_dir / f"quality_report_{requested_sample_size}.json", report)
    write_markdown(output_dir / f"quality_report_{requested_sample_size}.md", report)


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# train_mini ReasoningVQA Quality Sample",
        "",
        f"- status: {report['status']}",
        f"- sample_size: {report['sample_size']}",
        f"- total_rows: {report['total_rows']}",
        f"- issue_counts: {json.dumps(report['issue_counts'], ensure_ascii=False, sort_keys=True)}",
        f"- image_binding: {json.dumps(report['image_binding'], ensure_ascii=False, sort_keys=True)}",
        "",
    ]
    if report["row_issues_sample"]:
        lines.append("## Row Issues")
        for item in report["row_issues_sample"]:
            lines.append(
                f"- question_id={item.get('question_id')}: {', '.join(item.get('issues') or [])}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as input_file:
        for line in input_file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_text(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def semantic_quality_issues(row: dict[str, Any]) -> list[str]:
    selected_answer = selected_correct_answer(row)
    if selected_answer is None:
        return []
    issues = []
    if is_hardiness_naked_numeric_answer(row, selected_answer):
        issues.append("hardiness_naked_numeric_answer")
    if is_common_english_name_answer_mismatch(row, selected_answer):
        issues.append("common_english_answer_not_known_english_name")
    if is_weak_geography_route(row):
        issues.append("weak_geography_route")
    if is_historical_or_ambiguous_geography_answer(row, selected_answer):
        issues.append("historical_or_ambiguous_geography_answer")
    if is_weak_host_taxon_range_route(row):
        issues.append("weak_host_taxon_range_route")
    if is_awkward_recursive_template(row):
        issues.append("awkward_recursive_template")
    if is_weak_broader_class_route(row):
        issues.append("weak_broader_class_route")
    if is_plus_prefixed_numeric_answer(selected_answer):
        issues.append("plus_prefixed_numeric_answer")
    if is_weak_habitat_route(row):
        issues.append("weak_habitat_route")
    return issues


def normalize_quality_row(row: dict[str, Any]) -> dict[str, Any]:
    question = str(row.get("question") or "")
    normalized_question = normalize_question_text(question)
    if normalized_question == question:
        return row
    normalized = dict(row)
    normalized["question"] = normalized_question
    for field in ("qa_units", "reasoning_units", "qae_triplets"):
        if field in normalized:
            normalized[field] = rewrite_nested_text(
                normalized[field],
                question,
                normalized_question,
            )
    return normalized


def normalize_question_text(question: str) -> str:
    normalized = str(question)
    for old, new in QUESTION_REWRITES:
        if old in normalized:
            normalized = normalized.replace(old, new)
    return " ".join(normalized.split())


def selected_correct_answer(row: dict[str, Any]) -> str | None:
    answers = row.get("answers")
    correct = row.get("correct")
    if not isinstance(answers, list) or not isinstance(correct, list):
        return None
    if len(answers) != len(correct) or sum(1 for item in correct if item == 1) != 1:
        return None
    return str(answers[correct.index(1)]).strip()


def is_hardiness_naked_numeric_answer(row: dict[str, Any], selected_answer: str) -> bool:
    if not is_hardiness_row(row):
        return False
    return is_bare_numeric_answer(selected_answer)


def is_hardiness_row(row: dict[str, Any]) -> bool:
    question = normalize_text(row.get("question") or "")
    property_label = normalize_text(row.get("property_label") or "")
    return (
        "P8193" in row_property_ids(row)
        or "hardiness" in question
        or "耐寒" in str(row.get("question") or "")
        or "hardiness" in property_label
    )


def is_bare_numeric_answer(value: str) -> bool:
    return re.fullmatch(r"\d+(?:\.\d+)?", str(value).strip()) is not None


def is_plus_prefixed_numeric_answer(value: str) -> bool:
    return re.fullmatch(r"\+\d+(?:\.\d+)?", str(value).strip()) is not None


def is_common_english_name_answer_mismatch(
    row: dict[str, Any],
    selected_answer: str,
) -> bool:
    question = normalize_text(row.get("question") or "")
    if "common english name" not in question:
        return False
    known_names = known_english_common_names(row)
    return canonical_name(selected_answer) not in known_names


def known_english_common_names(row: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    inaturalist = row.get("inaturalist") or {}
    category = inaturalist.get("category") or {}
    root_concept = row.get("root_concept") or {}
    root = row.get("root") or {}
    for value in (
        inaturalist.get("common_name"),
        category.get("common_name"),
        root_concept.get("label"),
        root.get("label"),
    ):
        canonical = canonical_name(value)
        if canonical and not re.fullmatch(r"q\d+", canonical):
            names.add(canonical)
    return names


def canonical_name(value: Any) -> str:
    return " ".join(re.findall(r"[0-9a-z]+", str(value or "").casefold()))


def is_weak_geography_route(row: dict[str, Any]) -> bool:
    route = row_property_route(row)
    route_set = set(route)
    question = normalize_text(row.get("question") or "")
    return (
        bool(route_set & BIOGEOGRAPHY_PROPERTIES)
        and bool(route_set & GEOGRAPHY_CONTAINER_PROPERTIES)
    ) or (
        "taxon range" in question
        and any(
            phrase in question
            for phrase in (
                "which country",
                "which continent",
                "administrative territorial entity",
                "administrative area",
            )
        )
    )


def is_historical_or_ambiguous_geography_answer(
    row: dict[str, Any],
    selected_answer: str,
) -> bool:
    if not is_geography_row(row):
        return False
    return AMBIGUOUS_GEOGRAPHY_ANSWER_RE.search(selected_answer) is not None


def is_geography_row(row: dict[str, Any]) -> bool:
    route_set = set(row_property_route(row))
    question = normalize_text(row.get("question") or "")
    property_label = normalize_text(row.get("property_label") or "")
    return (
        bool(route_set & (BIOGEOGRAPHY_PROPERTIES | GEOGRAPHY_CONTAINER_PROPERTIES))
        or any(
            token in question
            for token in (
                "country",
                "continent",
                "administrative",
                "taxon range",
                "endemic",
                "indigenous",
                "invasive",
            )
        )
        or any(token in property_label for token in ("country", "continent", "administrative"))
    )


def is_weak_host_taxon_range_route(row: dict[str, Any]) -> bool:
    route = row_property_route(row)
    question = normalize_text(row.get("question") or "")
    return (
        "taxon range of the host associated" in question
        or ("P2975" in route and "P9714" in route)
    )


def is_awkward_recursive_template(row: dict[str, Any]) -> bool:
    question = normalize_text(row.get("question") or "")
    return (
        ("contains the" in question and "containing" in question)
        or "broader class contains the broader class" in question
        or question.count("associated with") >= 2
    )


def is_weak_broader_class_route(row: dict[str, Any]) -> bool:
    route = row_property_route(row)
    question = normalize_text(row.get("question") or "")
    return "P279" in route or "broader class" in question


def is_weak_habitat_route(row: dict[str, Any]) -> bool:
    route = row_property_route(row)
    question = normalize_text(row.get("question") or "")
    property_label = normalize_text(row.get("property_label") or "")
    return "P2974" in route or "habitat" in property_label or "habitat associated" in question


def row_property_route(row: dict[str, Any]) -> list[str]:
    for value in (
        row.get("route_properties"),
        (row.get("difficulty") or {}).get("property_route"),
        (row.get("evidence_refs") or {}).get("kg_property_route"),
        ((row.get("evidence_refs") or {}).get("kg") or {}).get("property_route"),
    ):
        if isinstance(value, list) and value:
            return [str(item) for item in value if str(item).strip()]
    property_id = row.get("property_id")
    return [str(property_id)] if isinstance(property_id, str) and property_id else []


def row_property_ids(row: dict[str, Any]) -> set[str]:
    property_ids: set[str] = set()
    for field in ("property_id",):
        value = row.get(field)
        if isinstance(value, str) and value:
            property_ids.add(value)
    for field in ("route_properties",):
        value = row.get(field)
        if isinstance(value, list):
            property_ids.update(str(item) for item in value if item)
    difficulty = row.get("difficulty") or {}
    difficulty_route = difficulty.get("property_route")
    if isinstance(difficulty_route, list):
        property_ids.update(str(item) for item in difficulty_route if item)
    evidence_refs = row.get("evidence_refs") or {}
    evidence_route = evidence_refs.get("kg_property_route")
    if isinstance(evidence_route, list):
        property_ids.update(str(item) for item in evidence_route if item)
    kg_evidence = evidence_refs.get("kg") or {}
    kg_route = kg_evidence.get("property_route")
    if isinstance(kg_route, list):
        property_ids.update(str(item) for item in kg_route if item)
    return property_ids


def rewrite_nested_text(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [rewrite_nested_text(item, old, new) for item in value]
    if isinstance(value, dict):
        return {
            key: rewrite_nested_text(item, old, new)
            for key, item in value.items()
        }
    return value


if __name__ == "__main__":
    raise SystemExit(main())

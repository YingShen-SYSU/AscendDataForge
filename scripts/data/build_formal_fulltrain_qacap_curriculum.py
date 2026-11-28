#!/usr/bin/env python3
"""Build the formal full-train QACAP curriculum.

The current full 100k strict and 100k recipe files are ShareGPT-only assets.
Only the 10k strict merged JSONL still carries structured Wikidata paths, so
this builder uses the 200k full mix as an answer-only regularizer and injects
path/cue supervision from the 10k path-preserved subset.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any


DATASET_INFO_ENTRY = {
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"},
    "tags": {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
    },
}


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def label(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("label", "value", "name", "text"):
            item = value.get(key)
            if item:
                return str(item)
    if value is None:
        return ""
    return str(value)


def image_path(row: dict[str, Any]) -> str:
    path = row.get("image_path") or row.get("image")
    if isinstance(path, dict):
        path = path.get("path") or path.get("file_name")
    return str(path or "")


def root_label(row: dict[str, Any]) -> str:
    return (
        label(row.get("root"))
        or label(row.get("root_concept"))
        or str(row.get("entity_name") or "the species")
    )


def path_items(row: dict[str, Any]) -> list[dict[str, Any]]:
    raw = row.get("path") or row.get("evidence_refs", {}).get("kg_path") or []
    return raw if isinstance(raw, list) else []


def path_ids(row: dict[str, Any]) -> tuple[str, ...]:
    ids: list[str] = []
    for item in path_items(row):
        prop = item.get("property") or {}
        ids.append(str(prop.get("id") or item.get("property_id") or item.get("property_uri") or ""))
    return tuple(ids)


def path_property_labels(row: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for item in path_items(row):
        prop = item.get("property") or {}
        labels.append(str(prop.get("label") or prop.get("id") or item.get("property_id") or "property"))
    return labels


def endpoint_labels(row: dict[str, Any]) -> list[str]:
    return [label(item.get("tail")) for item in path_items(row)]


def valid_reason_row(row: dict[str, Any]) -> tuple[str, tuple[str, ...], list[str], list[str], str] | None:
    image = image_path(row)
    ids = path_ids(row)
    endpoints = endpoint_labels(row)
    prop_labels = path_property_labels(row)
    if not image or not ids or not endpoints or len(ids) != len(endpoints):
        return None
    if any(not endpoint for endpoint in endpoints):
        return None
    return image, ids, prop_labels, endpoints, endpoints[-1]


def make_sample(user: str, assistant: str, image: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "images": [image],
    }


def caption_payload(caption: dict[str, Any]) -> dict[str, Any]:
    payload = caption.get("caption_payload") or {}
    return payload if isinstance(payload, dict) else {}


def cue_caption(caption: dict[str, Any]) -> str:
    return str(caption_payload(caption).get("cue_caption") or "").strip()


def species_hypothesis(caption: dict[str, Any], row: dict[str, Any]) -> str:
    payload = caption_payload(caption)
    return str(payload.get("species_hypothesis") or root_label(row)).strip()


def caption_is_good(caption: dict[str, Any]) -> bool:
    payload = caption_payload(caption)
    return bool(cue_caption(caption)) and not caption.get("error") and not payload.get("reject")


def p0_question_aware_caption_sample(row: dict[str, Any], caption: dict[str, Any]) -> dict[str, Any]:
    payload = caption_payload(caption)
    species = species_hypothesis(caption, row)
    cues = payload.get("supporting_visual_cues") or []
    cue_text = "; ".join(str(item) for item in cues[:5] if item)
    assistant_lines = [f"Visual cue caption: {cue_caption(caption)}", f"Species hypothesis: {species}"]
    if cue_text:
        assistant_lines.append(f"Supporting visual cues: {cue_text}")
    question = str(row.get("question") or caption.get("question") or "").strip()
    user = (
        "<image>\n"
        "Write a question-aware species/cue caption for this image. Focus on visible "
        "evidence that helps identify the species. Do not answer the Wikidata question "
        "or reveal the final endpoint.\n"
        f"Downstream question: {question}"
    )
    return make_sample(user, "\n".join(assistant_lines), image_path(row))


def p1_trace_sample(
    row: dict[str, Any],
    caption: dict[str, Any],
    image: str,
    ids: tuple[str, ...],
    prop_labels: list[str],
    endpoints: list[str],
    answer: str,
) -> dict[str, Any]:
    cue = cue_caption(caption)
    species = species_hypothesis(caption, row)
    question = str(row.get("question") or "").strip()
    route = " -> ".join(ids)
    user = (
        "<image>\n"
        "Answer the ReasoningVQA question by binding visual species recognition to the "
        "Wikidata path endpoints. Return compact visual recognition, endpoint trace, "
        "and final answer.\n"
        f"Question: {question}\n"
        f"Wikidata property route: {route}"
    )
    trace_lines = [
        f"Step {index + 1} endpoint ({ids[index]} {prop_labels[index]}): {endpoint}"
        for index, endpoint in enumerate(endpoints)
    ]
    assistant_lines = []
    if cue:
        assistant_lines.append(f"Visual species/cue caption: {cue}")
    assistant_lines.extend(
        [
            f"Identified species: {species}",
            *trace_lines,
            f"Final answer: {answer}",
        ]
    )
    assistant = "\n".join(assistant_lines)
    return make_sample(user, assistant, image)


def p2_answer_only_sample(row: dict[str, Any], image: str, ids: tuple[str, ...], answer: str) -> dict[str, Any]:
    question = str(row.get("question") or "").strip()
    route = " -> ".join(ids)
    user = (
        "<image>\n"
        "First identify the species in the image, then follow the recorded Wikidata "
        f"property route {route} to answer the question.\n"
        f"Question: {question}\n"
        "Answer with only the exact final answer text."
    )
    return make_sample(user, answer, image)


def update_dataset_info(path: Path, entries: dict[str, str]) -> None:
    info = read_json(path) if path.exists() else {}
    for name, file_name in entries.items():
        entry = dict(DATASET_INFO_ENTRY)
        entry["columns"] = dict(DATASET_INFO_ENTRY["columns"])
        entry["tags"] = dict(DATASET_INFO_ENTRY["tags"])
        entry["file_name"] = file_name
        info[name] = entry
    write_json(path, info)


def repeated(items: list[dict[str, Any]], times: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for _ in range(times):
        out.extend(items)
    return out


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    valid = valid_reason_row(row)
    answer = valid[-1] if valid is not None else label(row.get("final_answer"))
    return image_path(row), str(row.get("question") or ""), answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-caption-sharegpt", type=Path, required=True)
    parser.add_argument("--qwen-qa-sharegpt", type=Path, required=True)
    parser.add_argument("--full-mix-sharegpt", type=Path, required=True)
    parser.add_argument("--reason-jsonl", type=Path, required=True)
    parser.add_argument(
        "--full-reason-jsonl",
        type=Path,
        help=(
            "Optional full path-rich ReasoningVQA JSONL for P1/P2 supervision. "
            "When set, --reason-jsonl is treated as the caption-aligned source."
        ),
    )
    parser.add_argument("--caption-jsonl", type=Path, required=True)
    parser.add_argument("--output-p0", type=Path, required=True)
    parser.add_argument("--output-p1", type=Path, required=True)
    parser.add_argument("--output-p2", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--dataset-info", type=Path)
    parser.add_argument("--p0-name", default="formal_fulltrain_qacap_v1_p0_alignment")
    parser.add_argument("--p1-name", default="formal_fulltrain_qacap_v1_p1_trace_fullmix")
    parser.add_argument("--p2-name", default="formal_fulltrain_qacap_v1_p2_answer_fullmix")
    parser.add_argument("--p0-file-name", default="train_mini/formal_fulltrain_qacap_v1_p0_alignment_sharegpt.json")
    parser.add_argument("--p1-file-name", default="train_mini/formal_fulltrain_qacap_v1_p1_trace_fullmix_sharegpt.json")
    parser.add_argument("--p2-file-name", default="train_mini/formal_fulltrain_qacap_v1_p2_answer_fullmix_sharegpt.json")
    parser.add_argument("--path-repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260702)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rich_caption = read_json(args.rich_caption_sharegpt)
    qwen_qa = read_json(args.qwen_qa_sharegpt)
    full_mix = read_json(args.full_mix_sharegpt)
    caption_reason_rows = read_jsonl(args.reason_jsonl)
    reason_rows = read_jsonl(args.full_reason_jsonl) if args.full_reason_jsonl else caption_reason_rows
    captions_by_index = {
        int(item["row_index"]): item
        for item in read_jsonl(args.caption_jsonl)
        if isinstance(item.get("row_index"), int)
    }
    captions_by_key = {
        row_key(caption_reason_rows[index]): caption
        for index, caption in captions_by_index.items()
        if index < len(caption_reason_rows) and caption_is_good(caption)
    }

    p0_cue: list[dict[str, Any]] = []
    trace_samples: list[dict[str, Any]] = []
    answer_samples: list[dict[str, Any]] = []
    skipped = collections.Counter()
    route_counts = collections.Counter()
    hop_counts = collections.Counter()
    answer_counts = collections.Counter()
    captioned_path_rows = 0

    for index, row in enumerate(caption_reason_rows):
        caption = captions_by_index.get(index)
        if not caption:
            skipped["missing_caption"] += 1
            continue
        if not caption_is_good(caption):
            skipped["bad_caption"] += 1
            continue
        valid = valid_reason_row(row)
        if valid is None:
            skipped["invalid_reason_row"] += 1
            continue
        p0_cue.append(p0_question_aware_caption_sample(row, caption))

    for row in reason_rows:
        valid = valid_reason_row(row)
        if valid is None:
            skipped["invalid_full_reason_row"] += 1
            continue
        image, ids, prop_labels, endpoints, answer = valid
        caption = captions_by_key.get(row_key(row), {})
        if caption:
            captioned_path_rows += 1
        route_counts["->".join(ids)] += 1
        hop = row.get("hop") or row.get("difficulty", {}).get("hop")
        if hop is not None:
            hop_counts[str(hop)] += 1
        answer_counts[answer] += 1
        trace_samples.append(p1_trace_sample(row, caption, image, ids, prop_labels, endpoints, answer))
        answer_samples.append(p2_answer_only_sample(row, image, ids, answer))

    p0 = list(rich_caption) + list(qwen_qa) + p0_cue
    p1 = list(full_mix) + repeated(trace_samples, args.path_repeat)
    p2 = list(full_mix) + repeated(answer_samples, args.path_repeat)
    rng.shuffle(p0)
    rng.shuffle(p1)
    rng.shuffle(p2)

    write_json(args.output_p0, p0)
    write_json(args.output_p1, p1)
    write_json(args.output_p2, p2)

    summary = {
        "dataset_name": "formal_fulltrain_qacap_v1",
        "seed": args.seed,
        "p0_dataset_name": args.p0_name,
        "p1_dataset_name": args.p1_name,
        "p2_dataset_name": args.p2_name,
        "source_files": {
            "rich_caption_sharegpt": str(args.rich_caption_sharegpt),
            "qwen_qa_sharegpt": str(args.qwen_qa_sharegpt),
            "full_mix_sharegpt": str(args.full_mix_sharegpt),
            "caption_reason_jsonl": str(args.reason_jsonl),
            "full_reason_jsonl": str(args.full_reason_jsonl or args.reason_jsonl),
            "caption_jsonl": str(args.caption_jsonl),
        },
        "counts": {
            "rich_caption_rows": len(rich_caption),
            "qwen_qa_rows": len(qwen_qa),
            "full_mix_rows": len(full_mix),
            "caption_reason_rows": len(caption_reason_rows),
            "reason_rows": len(reason_rows),
            "caption_rows": len(captions_by_index),
            "p0_qacap_rows": len(p0_cue),
            "usable_path_rows": len(trace_samples),
            "captioned_path_rows": captioned_path_rows,
            "path_repeat": args.path_repeat,
            "p0_rows": len(p0),
            "p1_rows": len(p1),
            "p2_rows": len(p2),
        },
        "hop_counts_for_path_rows": dict(sorted(hop_counts.items(), key=lambda item: int(item[0]))),
        "route_top20_for_path_rows": route_counts.most_common(20),
        "answer_top20_for_path_rows": answer_counts.most_common(20),
        "skipped": dict(skipped),
        "policy": {
            "formal_full_train": True,
            "full_train_pool": "all 200k recipe100k+strict100k ShareGPT rows are used in P1 and P2",
            "path_limitation": "When --full-reason-jsonl is set, P1/P2 use the full path-rich ReasoningVQA JSONL; captions remain limited to caption_jsonl coverage.",
            "path_supervision": "question-aware cue caption + compact endpoint trace in P1, answer-only endpoint in P2",
            "visual_reasoning_design": "visual species identification is bound to Wikidata path endpoint supervision",
            "multiple_choice_prompts": False,
        },
    }
    write_json(args.summary_output, summary)

    if args.dataset_info:
        update_dataset_info(
            args.dataset_info,
            {
                args.p0_name: args.p0_file_name,
                args.p1_name: args.p1_file_name,
                args.p2_name: args.p2_file_name,
            },
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

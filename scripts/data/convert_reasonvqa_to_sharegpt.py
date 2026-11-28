from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LETTERS = "ABCD"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ReasonVQA JSONL rows to LLaMAFactory multimodal ShareGPT/OpenAI JSON."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("open_ended", "mc"),
        default="open_ended",
        help="open_ended supervises answer text; mc supervises option letters for legacy comparisons.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    return parser.parse_args()


def correct_answer_index(row: dict[str, Any]) -> int | None:
    if isinstance(row.get("correct_index"), int):
        return int(row["correct_index"])
    correct = row.get("correct") or []
    if len(correct) == 4 and sum(1 for value in correct if value == 1) == 1:
        return correct.index(1)
    return None


def correct_answer_text(row: dict[str, Any]) -> str | None:
    explicit = row.get("correct_answer")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    answers = row.get("answers") or []
    index = correct_answer_index(row)
    if index is None or index < 0 or index >= len(answers):
        return None
    answer = answers[index]
    return str(answer).strip() if str(answer).strip() else None


def convert_row(row: dict[str, Any], mode: str = "open_ended") -> dict[str, Any] | None:
    question = str(row.get("question") or "").strip()
    image_path = str(row.get("image_path") or "").strip()
    answer = correct_answer_text(row)
    if not question or not image_path or not answer:
        return None

    if mode == "open_ended":
        user_prompt = (
            f"<image>\n{question}\n"
            "Answer with the exact short answer text. Do not include option letters."
        )
        assistant_answer = answer
    elif mode == "mc":
        answers = row.get("answers") or []
        index = correct_answer_index(row)
        if len(answers) != 4 or index is None:
            return None
        options = "\n".join(f"{LETTERS[i]}. {answers[i]}" for i in range(4))
        user_prompt = (
            f"<image>\n{question}\n{options}\n"
            "Answer with the correct option letter only."
        )
        assistant_answer = LETTERS[index]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_answer},
        ],
        "images": [image_path],
    }


def convert_file(
    input_path: Path,
    output_path: Path,
    mode: str = "open_ended",
    limit: int | None = None,
) -> dict[str, int]:
    converted: list[dict[str, Any]] = []
    skipped = 0
    with input_path.open(encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if limit is not None and line_index >= limit:
                break
            row = json.loads(line)
            item = convert_row(row, mode=mode)
            if item is None:
                skipped += 1
                continue
            converted.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(converted, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"written": len(converted), "skipped": skipped}


def main() -> None:
    args = parse_args()
    summary = convert_file(
        args.input,
        args.output,
        mode=args.mode,
        limit=args.limit,
    )
    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

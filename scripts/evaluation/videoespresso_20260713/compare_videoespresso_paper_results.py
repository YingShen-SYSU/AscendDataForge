from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from aggregate_videoespresso_semantic_ds import PAPER_TASK_ORDER


PAPER_TABLE1_TASK_ORDER = PAPER_TASK_ORDER


def _paper_row(
    model: str,
    frames: str,
    params: str,
    tflops: str,
    values: list[float],
    avg: float,
) -> dict[str, Any]:
    return {
        "model": model,
        "frames": frames,
        "params": params,
        "tflops": tflops,
        "task_scores": dict(zip(PAPER_TABLE1_TASK_ORDER, values, strict=True)),
        "avg": avg,
        "source": "VideoEspresso CVPR 2025 Table 1",
    }


PAPER_TABLE1_ROWS = (
    _paper_row("GPT-4o", "FPS=3", "-", "-", [32.3, 16.7, 25.5, 22.8, 32.8, 27.5, 37.5, 28.6, 24.2, 19.3, 30.8, 30.2, 20.0, 22.0], 26.4),
    _paper_row("Qwen-VL-Max", "FPS=3", "-", "-", [33.9, 22.4, 23.5, 21.4, 26.2, 30.3, 41.7, 30.2, 27.4, 26.3, 20.0, 20.8, 16.7, 24.0], 26.0),
    _paper_row("LLaVA-1.5", "4", "7B", "14.50", [32.3, 21.3, 19.4, 17.1, 26.2, 20.2, 36.1, 33.3, 21.0, 21.1, 20.0, 35.8, 16.7, 18.0], 24.2),
    _paper_row("InternVL2", "FPS=1", "8B", "73.23", [33.9, 24.1, 27.6, 24.4, 42.6, 33.0, 45.8, 28.6, 19.4, 22.8, 21.5, 34.0, 20.0, 24.0], 28.7),
    _paper_row("LLaVA-N-Inter", "FPS=1", "7B", "62.78", [24.2, 23.6, 26.5, 19.2, 31.1, 32.1, 31.9, 17.5, 24.2, 21.1, 26.2, 30.2, 13.3, 20.0], 24.4),
    _paper_row("Qwen2-VL", "FPS=1", "7B", "64.60", [27.4, 23.0, 24.5, 23.5, 29.5, 31.2, 47.2, 31.7, 22.6, 28.1, 40.0, 22.6, 30.0, 18.0], 28.5),
    _paper_row("LongVA-DPO", "128", "7B", "465.4", [35.5, 14.9, 16.3, 19.0, 34.4, 22.0, 37.5, 23.8, 29.0, 22.8, 20.0, 37.7, 16.7, 12.0], 24.4),
    _paper_row("mPLUG-Owl3", "FPS=1", "7B", "89.78", [30.6, 23.6, 20.4, 22.3, 37.7, 29.4, 48.6, 34.9, 30.6, 24.6, 27.7, 24.5, 13.3, 24.0], 28.0),
    _paper_row("LLaVA-N-Video", "FPS=1", "7B", "60.42", [31.2, 20.2, 16.2, 17.6, 36.5, 32.7, 30.6, 24.5, 26.4, 24.5, 34.7, 20.8, 20.3, 17.0], 25.2),
    _paper_row("Ours", "2.36", "8.5B", "9.26", [45.2, 27.0, 33.7, 26.1, 39.3, 36.7, 55.6, 41.3, 30.6, 29.8, 30.8, 35.8, 20.0, 26.0], 34.1),
)


def _new_result_row(result: dict[str, Any]) -> dict[str, Any]:
    model = str(result["prediction_model"])
    official = result["official"]
    scores = official["task_scores"]
    if set(scores) != set(PAPER_TABLE1_TASK_ORDER):
        raise ValueError(f"{model} does not contain exactly the 14 paper tasks")
    paper_match = next((row for row in PAPER_TABLE1_ROWS if row["model"] == model), None)
    return {
        "model": model,
        "frames": str(result.get("frames") or "-"),
        "params": str(result.get("params") or "-"),
        "tflops": str(result.get("tflops") or "-"),
        "task_scores": {task: float(scores[task]) for task in PAPER_TABLE1_TASK_ORDER},
        "avg": float(official["macro_accuracy_0_100"]),
        "paper_match": paper_match["model"] if paper_match else None,
        "match_status": "matched_paper_row" if paper_match else "no_official_matched_row",
        "judge_note": "DeepSeek judge substitution; structurally comparable, not paper-identical",
    }


def build_comparison(new_results: list[dict[str, Any]]) -> dict[str, Any]:
    historical = next(row for row in PAPER_TABLE1_ROWS if row["model"] == "Qwen2-VL")
    return {
        "schema_version": "videoespresso_paper_comparison_v1",
        "paper_source": "VideoEspresso CVPR 2025 Table 1",
        "paper_task_order": list(PAPER_TABLE1_TASK_ORDER),
        "paper_rows": list(PAPER_TABLE1_ROWS),
        "new_results": [_new_result_row(result) for result in new_results],
        "historical_context": {
            **historical,
            "relationship": "historical-only",
            "note": "The paper reports Qwen2-VL with 7B parameters, not Qwen2.5-VL-7B or Qwen3-VL-4B.",
        },
        "comparability": {
            "paper_judge": "GPT-4o",
            "new_judge": "DeepSeek",
            "status": "protocol-structure-comparable-not-judge-identical",
        },
    }


def render_markdown(comparison: dict[str, Any]) -> str:
    headers = ["Model", "Frames", "Params", "TFLOPs", *PAPER_TABLE1_TASK_ORDER, "Avg.", "Status"]
    lines = [
        "# VideoEspresso Paper Comparison",
        "",
        "New rows use a DeepSeek judge substitution and are not paper-identical GPT-4o results.",
        "Qwen2-VL (7B) is historical-only context; the paper has no matched Qwen2.5-VL-7B or Qwen3-VL-4B row.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", *(["---:"] * (len(headers) - 2)), "---"]) + " |",
    ]
    for row in comparison["paper_rows"]:
        values = [row["model"], row["frames"], row["params"], row["tflops"], *(f"{row['task_scores'][task]:.1f}" for task in PAPER_TABLE1_TASK_ORDER), f"{row['avg']:.1f}", "paper"]
        lines.append("| " + " | ".join(values) + " |")
    for row in comparison["new_results"]:
        values = [row["model"], row["frames"], row["params"], row["tflops"], *(f"{row['task_scores'][task]:.2f}" for task in PAPER_TABLE1_TASK_ORDER), f"{row['avg']:.2f}", row["match_status"]]
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines)


def write_comparison(comparison: dict[str, Any], *, output_json: Path, output_md: Path) -> None:
    if output_json.exists() or output_md.exists():
        raise FileExistsError("Refusing to overwrite comparison outputs")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    output_md.write_text(render_markdown(comparison), encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", type=Path, default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.result]
    comparison = build_comparison(results)
    write_comparison(comparison, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

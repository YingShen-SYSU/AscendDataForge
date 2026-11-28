#!/usr/bin/env python3
"""Compare synthetic VideoVQA data with the official VideoEspresso test set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any, Iterable


TASK_ALIASES = {
    "Event Dynamic Analysis": "Event Dynamic",
    "Preparation Steps / Ingredient Analysis": "Preparation Steps",
}


def canonical_task(value: Any) -> str:
    task = str(value or "").strip()
    return TASK_ALIASES.get(task, task)


def read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}:{line_number}, got {type(row).__name__}"
                )
            rows.append(row)
    return rows


def _official_source(row: dict[str, Any]) -> str:
    parts = Path(str(row.get("video_path") or "")).parts
    if len(parts) >= 2 and parts[0] == "all_video":
        return parts[1]
    return parts[0] if parts else "Unknown"


def _synthetic_source(row: dict[str, Any]) -> str:
    video = row.get("video")
    if isinstance(video, dict) and video.get("source"):
        return str(video["source"])
    return _official_source({"video_path": (video or {}).get("video_path", "")}) if isinstance(video, dict) else "Unknown"


def _synthetic_video_path(row: dict[str, Any]) -> str:
    video = row.get("video")
    return str(video.get("video_path") or "") if isinstance(video, dict) else ""


def _distribution(values: Iterable[str]) -> dict[str, dict[str, float | int]]:
    counts = Counter(value for value in values if value)
    total = sum(counts.values())
    return {
        key: {
            "count": count,
            "pct": round(100.0 * count / total, 4) if total else 0.0,
        }
        for key, count in sorted(counts.items())
    }


def _mean(values: Iterable[int]) -> float:
    materialized = list(values)
    return round(sum(materialized) / len(materialized), 3) if materialized else 0.0


def _overview(
    rows: list[dict[str, Any]],
    *,
    video_paths: Iterable[str],
    sources: Iterable[str],
    frame_key: str,
) -> dict[str, int | float]:
    video_path_list = list(video_paths)
    source_list = list(sources)
    return {
        "qa_count": len(rows),
        "video_count": len({path for path in video_path_list if path}),
        "task_count": len({canonical_task(row.get("task")) for row in rows}),
        "source_count": len({source for source in source_list if source}),
        "avg_question_chars": _mean(len(str(row.get("question") or "")) for row in rows),
        "avg_answer_chars": _mean(len(str(row.get("answer") or "")) for row in rows),
        "avg_evidence_frames": _mean(
            len(row.get(frame_key) or [])
            for row in rows
            if isinstance(row.get(frame_key), list)
        ),
    }


def _total_variation_distance(
    first: dict[str, dict[str, float | int]],
    second: dict[str, dict[str, float | int]],
) -> float:
    keys = set(first) | set(second)
    distance = 0.5 * sum(
        abs(float(first.get(key, {}).get("pct", 0.0)) - float(second.get(key, {}).get("pct", 0.0)))
        for key in keys
    )
    return round(distance / 100.0, 4)


def build_distribution_summary(
    official_rows: list[dict[str, Any]], synthetic_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    official_sources = [_official_source(row) for row in official_rows]
    synthetic_sources = [_synthetic_source(row) for row in synthetic_rows]
    official_tasks = [canonical_task(row.get("task")) for row in official_rows]
    synthetic_tasks = [canonical_task(row.get("task")) for row in synthetic_rows]

    task_official = _distribution(official_tasks)
    task_synthetic = _distribution(synthetic_tasks)
    source_official = _distribution(official_sources)
    source_synthetic = _distribution(synthetic_sources)
    official_video_sources = {
        str(row.get("video_path") or ""): _official_source(row)
        for row in official_rows
        if row.get("video_path")
    }
    synthetic_video_sources = {
        _synthetic_video_path(row): _synthetic_source(row)
        for row in synthetic_rows
        if _synthetic_video_path(row)
    }
    source_video_official = _distribution(official_video_sources.values())
    source_video_synthetic = _distribution(synthetic_video_sources.values())

    task_deltas = {
        task: round(
            float(task_synthetic.get(task, {}).get("pct", 0.0))
            - float(task_official.get(task, {}).get("pct", 0.0)),
            4,
        )
        for task in sorted(set(task_official) | set(task_synthetic))
    }
    source_deltas = {
        source: round(
            float(source_synthetic.get(source, {}).get("pct", 0.0))
            - float(source_official.get(source, {}).get("pct", 0.0)),
            4,
        )
        for source in sorted(set(source_official) | set(source_synthetic))
    }
    source_video_deltas = {
        source: round(
            float(source_video_synthetic.get(source, {}).get("pct", 0.0))
            - float(source_video_official.get(source, {}).get("pct", 0.0)),
            4,
        )
        for source in sorted(
            set(source_video_official) | set(source_video_synthetic)
        )
    }

    return {
        "dataset_overview": {
            "official": _overview(
                official_rows,
                video_paths=(str(row.get("video_path") or "") for row in official_rows),
                sources=official_sources,
                frame_key="core_frames_paths",
            ),
            "synthetic": _overview(
                synthetic_rows,
                video_paths=(_synthetic_video_path(row) for row in synthetic_rows),
                sources=synthetic_sources,
                frame_key="evidence_frames",
            ),
        },
        "task_distribution": {
            "official": task_official,
            "synthetic": task_synthetic,
            "synthetic_minus_official_pct_points": task_deltas,
            "total_variation_distance": _total_variation_distance(
                task_official, task_synthetic
            ),
        },
        "source_distribution": {
            "official": source_official,
            "synthetic": source_synthetic,
            "synthetic_minus_official_pct_points": source_deltas,
            "total_variation_distance": _total_variation_distance(
                source_official, source_synthetic
            ),
        },
        "source_video_distribution": {
            "official": source_video_official,
            "synthetic": source_video_synthetic,
            "synthetic_minus_official_pct_points": source_video_deltas,
            "total_variation_distance": _total_variation_distance(
                source_video_official, source_video_synthetic
            ),
        },
        "reasoning_axis_distribution": _distribution(
            str(row.get("reasoning_axis") or "") for row in synthetic_rows
        ),
    }


def _svg_text(
    elements: list[str], x: float, y: float, value: str, *, size: int = 12,
    weight: str = "normal", anchor: str = "start", fill: str = "#222222",
) -> None:
    elements.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}" fill="{fill}">{escape(value)}</text>'
    )


def _svg_panel(elements: list[str], x: int, y: int, width: int, height: int, title: str) -> None:
    elements.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" '
        'fill="#ffffff" stroke="#d9dee8"/>'
    )
    _svg_text(elements, x + 22, y + 34, title, size=17, weight="bold")


def _svg_grouped_bars(
    elements: list[str], *, x: int, y: int, width: int, height: int,
    labels: list[str], official: list[float], synthetic: list[float], title: str,
) -> None:
    _svg_panel(elements, x, y, width, height, title)
    label_width = 205
    plot_x = x + label_width
    plot_width = width - label_width - 62
    top = y + 68
    row_height = (height - 95) / max(len(labels), 1)
    max_value = max([*official, *synthetic, 1.0])
    scale_max = max(10.0, (int(max_value / 5.0) + 2) * 5.0)
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        grid_x = plot_x + plot_width * fraction
        elements.append(
            f'<line x1="{grid_x:.1f}" y1="{top - 10:.1f}" x2="{grid_x:.1f}" '
            f'y2="{y + height - 28:.1f}" stroke="#e8ebf0"/>'
        )
        _svg_text(
            elements, grid_x, y + height - 10, f"{scale_max * fraction:.0f}%",
            size=10, anchor="middle", fill="#667085",
        )
    for index, label in enumerate(labels):
        center_y = top + row_height * (index + 0.5)
        _svg_text(elements, plot_x - 12, center_y + 4, label, size=11, anchor="end")
        for value, offset, color in (
            (official[index], -5.5, "#4C78A8"),
            (synthetic[index], 5.5, "#F58518"),
        ):
            bar_width = plot_width * value / scale_max
            elements.append(
                f'<rect x="{plot_x:.1f}" y="{center_y + offset - 4:.1f}" '
                f'width="{bar_width:.1f}" height="8" rx="2" fill="{color}"/>'
            )
            _svg_text(
                elements, plot_x + bar_width + 5, center_y + offset + 3,
                f"{value:.1f}%", size=9, fill="#475467",
            )


def _svg_single_bars(
    elements: list[str], *, x: int, y: int, width: int, height: int,
    labels: list[str], values: list[float], title: str, color: str,
) -> None:
    _svg_panel(elements, x, y, width, height, title)
    label_width = 185
    plot_x = x + label_width
    plot_width = width - label_width - 70
    top = y + 68
    row_height = (height - 90) / max(len(labels), 1)
    max_value = max([*values, 1.0])
    for index, (label, value) in enumerate(zip(labels, values)):
        center_y = top + row_height * (index + 0.5)
        _svg_text(elements, plot_x - 12, center_y + 4, label, size=11, anchor="end")
        bar_width = plot_width * value / max_value
        elements.append(
            f'<rect x="{plot_x:.1f}" y="{center_y - 7:.1f}" width="{bar_width:.1f}" '
            f'height="14" rx="3" fill="{color}"/>'
        )
        _svg_text(elements, plot_x + bar_width + 6, center_y + 4, f"{value:.1f}%", size=10)


def _svg_delta_bars(
    elements: list[str], *, x: int, y: int, width: int, height: int,
    labels: list[str], values: list[float], title: str,
) -> None:
    _svg_panel(elements, x, y, width, height, title)
    label_width = 205
    plot_x = x + label_width
    plot_width = width - label_width - 55
    zero_x = plot_x + plot_width / 2
    top = y + 68
    row_height = (height - 90) / max(len(labels), 1)
    max_abs = max([abs(value) for value in values] + [1.0])
    elements.append(
        f'<line x1="{zero_x:.1f}" y1="{top - 8:.1f}" x2="{zero_x:.1f}" '
        f'y2="{y + height - 22:.1f}" stroke="#344054"/>'
    )
    for index, (label, value) in enumerate(zip(labels, values)):
        center_y = top + row_height * (index + 0.5)
        _svg_text(elements, plot_x - 12, center_y + 4, label, size=11, anchor="end")
        bar_width = (plot_width / 2 - 8) * abs(value) / max_abs
        bar_x = zero_x if value >= 0 else zero_x - bar_width
        color = "#F58518" if value >= 0 else "#4C78A8"
        elements.append(
            f'<rect x="{bar_x:.1f}" y="{center_y - 6:.1f}" width="{bar_width:.1f}" '
            f'height="12" rx="2" fill="{color}"/>'
        )
        text_x = bar_x + bar_width + 5 if value >= 0 else bar_x - 5
        _svg_text(
            elements, text_x, center_y + 4, f"{value:+.1f}", size=9,
            anchor="start" if value >= 0 else "end",
        )


def write_svg(summary: dict[str, Any], path: Path) -> None:
    width, height = 1800, 1420
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f5f7fb"/>',
        '<style>text { font-family: Arial, Helvetica, sans-serif; }</style>',
    ]
    official_n = summary["dataset_overview"]["official"]["qa_count"]
    synthetic_n = summary["dataset_overview"]["synthetic"]["qa_count"]
    _svg_text(
        elements, 50, 48,
        f"VideoVQA distribution comparison: Synthetic (n={synthetic_n}) vs Official test (n={official_n})",
        size=25, weight="bold",
    )
    elements.append('<rect x="1160" y="27" width="18" height="12" fill="#4C78A8"/>')
    _svg_text(elements, 1186, 38, "Official test", size=12)
    elements.append('<rect x="1300" y="27" width="18" height="12" fill="#F58518"/>')
    _svg_text(elements, 1326, 38, "Synthetic", size=12)

    task_data = summary["task_distribution"]
    tasks = sorted(
        set(task_data["official"]) | set(task_data["synthetic"]),
        key=lambda name: float(task_data["official"].get(name, {}).get("pct", 0.0)),
        reverse=True,
    )
    _svg_grouped_bars(
        elements, x=40, y=75, width=850, height=640, labels=tasks,
        official=[float(task_data["official"].get(name, {}).get("pct", 0.0)) for name in tasks],
        synthetic=[float(task_data["synthetic"].get(name, {}).get("pct", 0.0)) for name in tasks],
        title="Task distribution",
    )

    source_data = summary["source_distribution"]
    sources = sorted(set(source_data["official"]) | set(source_data["synthetic"]))
    _svg_grouped_bars(
        elements, x=910, y=75, width=850, height=640, labels=sources,
        official=[float(source_data["official"].get(name, {}).get("pct", 0.0)) for name in sources],
        synthetic=[float(source_data["synthetic"].get(name, {}).get("pct", 0.0)) for name in sources],
        title="Source dataset distribution (QA level)",
    )

    axis_data = summary["reasoning_axis_distribution"]
    axis_names = sorted(axis_data, key=lambda name: float(axis_data[name]["pct"]), reverse=True)
    _svg_single_bars(
        elements, x=40, y=735, width=850, height=640, labels=axis_names,
        values=[float(axis_data[name]["pct"]) for name in axis_names],
        title="Synthetic reasoning-axis distribution", color="#54A24B",
    )

    deltas = task_data["synthetic_minus_official_pct_points"]
    delta_tasks = sorted(deltas, key=lambda name: float(deltas[name]))
    _svg_delta_bars(
        elements, x=910, y=735, width=850, height=640, labels=delta_tasks,
        values=[float(deltas[name]) for name in delta_tasks],
        title="Task shift: Synthetic minus Official (percentage points)",
    )
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _distribution_rows(summary: dict[str, Any], section: str) -> list[str]:
    data = summary[section]
    keys = sorted(set(data["official"]) | set(data["synthetic"]))
    rows = []
    for key in keys:
        official = data["official"].get(key, {"count": 0, "pct": 0.0})
        synthetic = data["synthetic"].get(key, {"count": 0, "pct": 0.0})
        delta = data["synthetic_minus_official_pct_points"][key]
        rows.append(
            f"| {key} | {official['count']} | {official['pct']:.2f}% | "
            f"{synthetic['count']} | {synthetic['pct']:.2f}% | {delta:+.2f} pp |"
        )
    return rows


def write_markdown(summary: dict[str, Any], plot_name: str, path: Path) -> None:
    overview = summary["dataset_overview"]
    task_deltas = summary["task_distribution"]["synthetic_minus_official_pct_points"]
    source_deltas = summary["source_distribution"]["synthetic_minus_official_pct_points"]
    source_video_deltas = summary["source_video_distribution"][
        "synthetic_minus_official_pct_points"
    ]
    task_over = sorted(task_deltas.items(), key=lambda item: item[1], reverse=True)[:3]
    task_under = sorted(task_deltas.items(), key=lambda item: item[1])[:3]
    source_over = sorted(source_deltas.items(), key=lambda item: item[1], reverse=True)[:2]
    source_under = sorted(source_deltas.items(), key=lambda item: item[1])[:2]
    source_video_over = sorted(
        source_video_deltas.items(), key=lambda item: item[1], reverse=True
    )[:2]
    source_video_under = sorted(source_video_deltas.items(), key=lambda item: item[1])[:2]

    lines = [
        "# VideoVQA 自合成数据与官方测试集分布对比",
        "",
        f"![分布对比图]({plot_name})",
        "",
        "## 数据口径",
        "",
        "- 官方集：VideoEspresso-Test `bench_hard.json`，按 QA 样本统计。",
        f"- 自合成集：最终 {overview['synthetic']['qa_count']} 条 reasoning QA，覆盖 {overview['synthetic']['video_count']} 个唯一视频；同一视频可生成多条 QA。",
        "- `Event Dynamic Analysis` 与 `Event Dynamic`、`Preparation Steps / Ingredient Analysis` 与 `Preparation Steps` 已归一为同一任务。",
        f"- 主图使用占比而非原始计数，以消除 {overview['official']['qa_count']:,} 与 {overview['synthetic']['qa_count']:,} 的样本规模差异。",
        "",
        "## 总览",
        "",
        "| 指标 | 官方测试集 | 自合成集 |",
        "| --- | ---: | ---: |",
        f"| QA 数 | {overview['official']['qa_count']} | {overview['synthetic']['qa_count']} |",
        f"| 唯一视频数 | {overview['official']['video_count']} | {overview['synthetic']['video_count']} |",
        f"| 任务类型数 | {overview['official']['task_count']} | {overview['synthetic']['task_count']} |",
        f"| 来源数据集数 | {overview['official']['source_count']} | {overview['synthetic']['source_count']} |",
        f"| 平均问题字符数 | {overview['official']['avg_question_chars']:.2f} | {overview['synthetic']['avg_question_chars']:.2f} |",
        f"| 平均答案字符数 | {overview['official']['avg_answer_chars']:.2f} | {overview['synthetic']['avg_answer_chars']:.2f} |",
        f"| 平均 evidence/core-frame 数 | {overview['official']['avg_evidence_frames']:.2f} | {overview['synthetic']['avg_evidence_frames']:.2f} |",
        "",
        "## 主要结论",
        "",
        f"- 两边均覆盖 {overview['synthetic']['task_count']} 类任务，但任务分布的总变差距离为 **{summary['task_distribution']['total_variation_distance']:.3f}**；0 表示完全一致，1 表示完全不重叠。",
        "- 自合成集相对明显偏高："
        + "、".join(f"{name} ({delta:+.2f} pp)" for name, delta in task_over)
        + "。",
        "- 自合成集相对明显偏低："
        + "、".join(f"{name} ({delta:+.2f} pp)" for name, delta in task_under)
        + "。",
        f"- 来源分布的总变差距离为 **{summary['source_distribution']['total_variation_distance']:.3f}**。偏高来源："
        + "、".join(f"{name} ({delta:+.2f} pp)" for name, delta in source_over)
        + "；偏低来源："
        + "、".join(f"{name} ({delta:+.2f} pp)" for name, delta in source_under)
        + "。",
        f"- 去重到唯一视频后，来源分布总变差距离为 **{summary['source_video_distribution']['total_variation_distance']:.3f}**。偏高来源："
        + "、".join(f"{name} ({delta:+.2f} pp)" for name, delta in source_video_over)
        + "；偏低来源："
        + "、".join(f"{name} ({delta:+.2f} pp)" for name, delta in source_video_under)
        + "。这一口径更接近选样偏移。",
        "",
        "## 任务类型分布",
        "",
        "| 任务 | 官方数量 | 官方占比 | 合成数量 | 合成占比 | 差值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *_distribution_rows(summary, "task_distribution"),
        "",
        "## 来源数据集分布",
        "",
        "| 来源 | 官方数量 | 官方占比 | 合成数量 | 合成占比 | 差值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *_distribution_rows(summary, "source_distribution"),
        "",
        "## 来源数据集分布（唯一视频级）",
        "",
        "| 来源 | 官方视频数 | 官方占比 | 合成视频数 | 合成占比 | 差值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *_distribution_rows(summary, "source_video_distribution"),
        "",
        "## 自合成集推理轴分布",
        "",
        "| 推理轴 | 数量 | 占比 |",
        "| --- | ---: | ---: |",
    ]
    for name, values in sorted(
        summary["reasoning_axis_distribution"].items(),
        key=lambda item: float(item[1]["pct"]),
        reverse=True,
    ):
        lines.append(f"| {name} | {values['count']} | {values['pct']:.2f}% |")
    lines.extend(
        [
            "",
            "## 解读限制",
            "",
            f"官方测试集每条记录对应一个官方 QA；自合成集从最终 {overview['synthetic']['video_count']} 个唯一视频扩展为 {overview['synthetic']['qa_count']} 条 QA。因统计单位均为 QA，任务分布适合衡量训练监督的组成，但来源分布会放大高产视频的权重。若要评价视频选择本身，应另按唯一视频去重统计。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--official-json",
        type=Path,
        default=Path("/data/wenjt/vid-ops/datasets/VideoEspresso-Test/bench_hard.json"),
    )
    parser.add_argument(
        "--synthetic-jsonl",
        type=Path,
        default=Path(
            "outputs/videoespresso_test_500_delivery_20260707/"
            "videoespresso_reasoning_vqa_500_compact.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/videoespresso_distribution_comparison_20260803"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    official_rows = read_json(args.official_json)
    synthetic_rows = read_jsonl(args.synthetic_jsonl)
    summary = build_distribution_summary(official_rows, synthetic_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "video_vqa_distribution_summary.json"
    plot_path = args.output_dir / "video_vqa_distribution_comparison.svg"
    markdown_path = args.output_dir / "video_vqa_distribution_comparison.md"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_svg(summary, plot_path)
    write_markdown(summary, plot_path.name, markdown_path)

    print(f"official_qa={len(official_rows)} synthetic_qa={len(synthetic_rows)}")
    print(f"summary={json_path}")
    print(f"plot={plot_path}")
    print(f"report={markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

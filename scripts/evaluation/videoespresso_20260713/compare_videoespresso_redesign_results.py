#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson_interval(correct: int, total: int, z: float = 1.96) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def canonical_task_name(value: Any) -> str:
    task = str(value or "Unknown")
    return {
        "Event Dynamic": "Event Dynamic Analysis",
        "Preparation Steps": "Preparation Steps / Ingredient Analysis",
    }.get(task, task)


def dataset_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        task = canonical_task_name(row.get("task") or row.get("paper_task"))
        by_task[task].append(row)
    tasks: dict[str, Any] = {}
    for task, task_rows in sorted(by_task.items()):
        correct = sum(bool(row.get("correct")) for row in task_rows)
        tasks[task] = {
            "count": len(task_rows),
            "proportion": len(task_rows) / len(rows) if rows else 0.0,
            "correct": correct,
            "accuracy": correct / len(task_rows),
            "wilson_95": wilson_interval(correct, len(task_rows)),
        }
    correct = sum(bool(row.get("correct")) for row in rows)
    return {
        "rows": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else 0.0,
        "wilson_95": wilson_interval(correct, len(rows)),
        "macro_task_accuracy": (
            sum(item["accuracy"] for item in tasks.values()) / len(tasks) if tasks else 0.0
        ),
        "tasks": tasks,
    }


def _paired_subset(
    old_map: Mapping[str, Mapping[str, Any]],
    new_map: Mapping[str, Mapping[str, Any]],
    ids: Iterable[str],
) -> dict[str, Any]:
    selected = list(ids)
    old_correct = sum(bool(old_map[row_id].get("correct")) for row_id in selected)
    new_correct = sum(bool(new_map[row_id].get("correct")) for row_id in selected)
    counts = {"correct_to_incorrect": 0, "incorrect_to_correct": 0, "same": 0}
    for row_id in selected:
        old_value = bool(old_map[row_id].get("correct"))
        new_value = bool(new_map[row_id].get("correct"))
        if old_value and not new_value:
            counts["correct_to_incorrect"] += 1
        elif not old_value and new_value:
            counts["incorrect_to_correct"] += 1
        else:
            counts["same"] += 1
    total = len(selected)
    return {
        "rows": total,
        "old_accuracy": old_correct / total if total else 0.0,
        "new_accuracy": new_correct / total if total else 0.0,
        "accuracy_delta": (new_correct - old_correct) / total if total else 0.0,
        **counts,
    }


def paired_comparison(
    old_rows: Sequence[Mapping[str, Any]],
    new_rows: Sequence[Mapping[str, Any]],
    *,
    redesigned_ids: set[str],
) -> dict[str, Any]:
    old_map = {str(row["id"]): row for row in old_rows}
    new_map = {str(row["id"]): row for row in new_rows}
    if set(old_map) != set(new_map):
        raise ValueError("Old and new judgment IDs must match exactly")
    all_ids = list(old_map)
    if not redesigned_ids <= set(old_map):
        raise ValueError("Redesigned IDs are missing from paired judgments")
    return {
        "all": _paired_subset(old_map, new_map, all_ids),
        "redesigned": _paired_subset(old_map, new_map, sorted(redesigned_ids)),
        "unchanged": _paired_subset(
            old_map, new_map, [row_id for row_id in all_ids if row_id not in redesigned_ids]
        ),
    }


def redesigned_ids_from_manifests(
    old_manifest: Sequence[Mapping[str, Any]],
    new_manifest: Sequence[Mapping[str, Any]],
) -> set[str]:
    old_map = {str(row["id"]): row for row in old_manifest}
    new_map = {str(row["id"]): row for row in new_manifest}
    if set(old_map) != set(new_map):
        raise ValueError("Old and new manifest IDs must match exactly")
    return {
        row_id
        for row_id, new_row in new_map.items()
        if new_row.get("redesign_provenance")
        or new_row.get("question") != old_map[row_id].get("question")
        or new_row.get("answer") != old_map[row_id].get("answer")
    }


def controlled_new_rows(
    old_rows: Sequence[Mapping[str, Any]],
    new_rows: Sequence[Mapping[str, Any]],
    redesigned_ids: set[str],
) -> list[dict[str, Any]]:
    old_map = {str(row["id"]): row for row in old_rows}
    new_map = {str(row["id"]): row for row in new_rows}
    if set(old_map) != set(new_map):
        raise ValueError("Old and new judgment IDs must match exactly")
    return [
        dict(new_map[row_id] if row_id in redesigned_ids else old_map[row_id])
        for row_id in old_map
    ]


def distribution_effect(
    synthetic: Mapping[str, Any], official: Mapping[str, Any]
) -> dict[str, Any]:
    synthetic_tasks = synthetic.get("tasks") or {}
    official_tasks = official.get("tasks") or {}
    common = sorted(set(synthetic_tasks) & set(official_tasks))
    official_total = sum(official_tasks[task]["count"] for task in common)
    if not common or not official_total:
        raise ValueError("No common task distribution for reweighting")
    reweighted = sum(
        synthetic_tasks[task]["accuracy"]
        * official_tasks[task]["count"]
        / official_total
        for task in common
    )
    composition = reweighted - float(synthetic["accuracy"])
    difficulty = float(official["accuracy"]) - reweighted
    return {
        "common_tasks": common,
        "official_rows_in_common_tasks": official_total,
        "synthetic_reweighted_to_official": reweighted,
        "observed_accuracy_gap_official_minus_synthetic": (
            float(official["accuracy"]) - float(synthetic["accuracy"])
        ),
        "composition_effect": composition,
        "within_task_difficulty_effect": difficulty,
    }


def cohen_kappa_binary(
    first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    first_map = {str(row["id"]): bool(row.get("correct")) for row in first}
    second_map = {str(row["id"]): bool(row.get("correct")) for row in second}
    if set(first_map) != set(second_map):
        raise ValueError("Kappa inputs must contain identical IDs")
    ids = list(first_map)
    agreement = sum(first_map[row_id] == second_map[row_id] for row_id in ids) / len(ids)
    p1 = sum(first_map.values()) / len(ids)
    p2 = sum(second_map.values()) / len(ids)
    expected = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (agreement - expected) / (1 - expected) if expected != 1 else 1.0
    return {"rows": len(ids), "agreement": agreement, "cohen_kappa": kappa}


def merge_judgment_shards(
    manifest: Sequence[Mapping[str, Any]], shard_root: Path
) -> list[dict[str, Any]]:
    files = sorted(shard_root.rglob("judgments.jsonl"))
    if not files:
        raise FileNotFoundError(f"No judgment shards under {shard_root}")
    rows = [row for path in files for row in read_jsonl(path)]
    row_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = str(row.get("id") or "")
        if not row_id or row_id in row_map:
            raise ValueError("Judgment shards contain missing or duplicate IDs")
        row_map[row_id] = row
    manifest_ids = [str(row["id"]) for row in manifest]
    if set(row_map) != set(manifest_ids):
        raise ValueError(
            f"Judgment coverage mismatch: expected={len(manifest_ids)}, actual={len(row_map)}"
        )
    return [row_map[row_id] for row_id in manifest_ids]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-manifest", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--official-manifest", type=Path, required=True)
    parser.add_argument("--old-shards", type=Path, required=True)
    parser.add_argument("--new-shards", type=Path, required=True)
    parser.add_argument("--official-shards", type=Path, required=True)
    parser.add_argument("--old-ds-judgments", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    old_manifest = read_jsonl(args.old_manifest)
    new_manifest = read_jsonl(args.new_manifest)
    official_manifest = read_jsonl(args.official_manifest)
    old_rows = merge_judgment_shards(old_manifest, args.old_shards)
    new_rows = merge_judgment_shards(new_manifest, args.new_shards)
    official_rows = merge_judgment_shards(official_manifest, args.official_shards)
    args.output_root.mkdir(parents=True, exist_ok=True)
    old_output = args.output_root / "old500_judgments.jsonl"
    new_output = args.output_root / "new500_judgments.jsonl"
    official_output = args.output_root / "official1382_judgments.jsonl"
    write_jsonl(old_output, old_rows)
    write_jsonl(new_output, new_rows)
    write_jsonl(official_output, official_rows)

    old_metrics = dataset_metrics(old_rows)
    official_metrics = dataset_metrics(official_rows)
    redesigned_ids = redesigned_ids_from_manifests(old_manifest, new_manifest)
    new_raw_metrics = dataset_metrics(new_rows)
    controlled_rows = controlled_new_rows(old_rows, new_rows, redesigned_ids)
    new_metrics = dataset_metrics(controlled_rows)
    controlled_output = args.output_root / "new500_controlled_judgments.jsonl"
    write_jsonl(controlled_output, controlled_rows)
    task_comparison = {
        task: {
            "old_count": old_metrics["tasks"].get(task, {}).get("count", 0),
            "new_count": new_metrics["tasks"].get(task, {}).get("count", 0),
            "official_count": official_metrics["tasks"].get(task, {}).get("count", 0),
            "old_accuracy": old_metrics["tasks"].get(task, {}).get("accuracy"),
            "new_accuracy": new_metrics["tasks"].get(task, {}).get("accuracy"),
            "official_accuracy": official_metrics["tasks"].get(task, {}).get("accuracy"),
        }
        for task in sorted(
            set(old_metrics["tasks"])
            | set(new_metrics["tasks"])
            | set(official_metrics["tasks"])
        )
    }
    comparison: dict[str, Any] = {
        "schema_version": "videoespresso_redesign_independent_comparison_v1",
        "success": True,
        "judge_model": sorted(
            {
                str(row.get("judge_model") or (row.get("api_meta") or {}).get("model"))
                for row in old_rows + new_rows + official_rows
            }
        ),
        "old500": old_metrics,
        "new500_controlled": new_metrics,
        "new500_raw_rejudged": new_raw_metrics,
        "official1382": official_metrics,
        "paired_old_vs_new_raw_rejudged": paired_comparison(
            old_rows, new_rows, redesigned_ids=redesigned_ids
        ),
        "paired_old_vs_new_controlled": paired_comparison(
            old_rows, controlled_rows, redesigned_ids=redesigned_ids
        ),
        "new_vs_official_distribution": distribution_effect(new_metrics, official_metrics),
        "task_comparison": task_comparison,
        "artifacts": {
            "old500": {"path": str(old_output), "sha256": sha256_file(old_output)},
            "new500": {"path": str(new_output), "sha256": sha256_file(new_output)},
            "new500_controlled": {
                "path": str(controlled_output),
                "sha256": sha256_file(controlled_output),
            },
            "official1382": {"path": str(official_output), "sha256": sha256_file(official_output)},
        },
        "errors": [],
    }
    if args.old_ds_judgments is not None:
        ds_rows = read_jsonl(args.old_ds_judgments)
        comparison["llama_vs_deepseek_old500"] = cohen_kappa_binary(old_rows, ds_rows)
    write_json(args.output_root / "comparison.json", comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

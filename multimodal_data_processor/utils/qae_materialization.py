from __future__ import annotations

from copy import deepcopy
from typing import Any


TRIPLET_OPTIONAL_KEYS = (
    "choices",
    "correct",
    "triplet_type",
    "question_type",
    "question_plan",
    "planning_trace",
    "grounding_level",
    "evidence_refs",
    "scaffold_id",
    "source_qa_draft_id",
    "materialized_by",
    "materializer_model_path",
    "llm_materialization_analysis",
    "llm_original_answer",
    "answer_rewrite_reason",
    "llm_original_question",
    "question_rewrite_reason",
    "evidence_frame_indices",
    "evidence_frame_rationale",
)


def materialize_qae_units(
    qa_units: list[dict[str, Any]],
    *,
    materialization_mode: str = "DIRECT_BINDING",
    triplet_id_prefix: str = "tri",
    preserve_triplet_ids: bool = True,
    source_count: int | None = None,
    source_count_metric_key: str | None = None,
) -> dict[str, Any]:
    if not isinstance(qa_units, list):
        raise ValueError("qa_units must be a list.")

    triplets = []
    reasoning_units = []
    llm_count = 0
    mode = str(materialization_mode or "DIRECT_BINDING").upper()
    for index, unit in enumerate(qa_units, start=1):
        if not isinstance(unit, dict):
            raise ValueError("Each qa_unit must be a dict.")
        triplet = materialize_qae_unit(
            unit,
            index=index,
            materialization_mode=mode,
            triplet_id_prefix=triplet_id_prefix,
            preserve_triplet_ids=preserve_triplet_ids,
        )
        triplets.append(triplet)
        if unit.get("materialized_by"):
            llm_count += 1
        reasoning_units.extend(_unit_reasoning_units(unit))

    metrics = {
        "total_qa_units": len(qa_units),
        "total_triplets": len(triplets),
        "llm_materialized_triplets": llm_count,
    }
    if source_count_metric_key and source_count is not None:
        metrics[str(source_count_metric_key)] = source_count
    return {
        "materialization_mode": mode,
        "global_metrics": metrics,
        "qae_triplets": triplets,
        "reasoning_units": reasoning_units,
    }


def materialize_qae_unit(
    unit: dict[str, Any],
    *,
    index: int,
    materialization_mode: str,
    triplet_id_prefix: str,
    preserve_triplet_ids: bool,
) -> dict[str, Any]:
    question = str(unit.get("question") or "").strip()
    answer = str(unit.get("answer") or "").strip()
    if not question or not answer:
        unit_id = unit.get("unit_id") or unit.get("id") or index
        raise ValueError(f"qa_unit {unit_id} must include question and answer.")

    triplet_id = _triplet_id_for_unit(
        unit,
        index=index,
        triplet_id_prefix=triplet_id_prefix,
        preserve_triplet_ids=preserve_triplet_ids,
    )
    triplet = {
        "id": triplet_id,
        "triplet_id": triplet_id,
    }
    source_unit_id = unit.get("unit_id") or unit.get("id")
    if source_unit_id is not None:
        triplet["source_unit_id"] = str(source_unit_id)
    triplet["question"] = question
    triplet["answer"] = answer
    for key in TRIPLET_OPTIONAL_KEYS:
        value = unit.get(key)
        if _has_value(value):
            triplet[key] = deepcopy(value)
    triplet["materialization_mode"] = materialization_mode
    return triplet


def _triplet_id_for_unit(
    unit: dict[str, Any],
    *,
    index: int,
    triplet_id_prefix: str,
    preserve_triplet_ids: bool,
) -> str:
    if preserve_triplet_ids:
        for key in ("triplet_id", "id"):
            value = unit.get(key)
            if value is not None and str(value).strip():
                return str(value)
    return f"{triplet_id_prefix}_{index:06d}"


def _unit_reasoning_units(unit: dict[str, Any]) -> list[dict[str, Any]]:
    value = unit.get("reasoning_units")
    if isinstance(value, list):
        return [deepcopy(item) for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [deepcopy(value)]
    value = unit.get("reasoning_unit")
    if isinstance(value, dict):
        return [deepcopy(value)]
    return []


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if value == "":
        return False
    if isinstance(value, (list, tuple, dict, set)) and not value:
        return False
    return True


__all__ = [
    "TRIPLET_OPTIONAL_KEYS",
    "materialize_qae_unit",
    "materialize_qae_units",
]

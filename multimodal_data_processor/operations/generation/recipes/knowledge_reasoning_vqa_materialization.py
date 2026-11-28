from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .knowledge_reasoning_vqa_paths import (
    generate_reasonvqa_rows_from_wikidata_paths,
)


@dataclass(frozen=True)
class ReasoningVqaSourceSpec:
    source_id: str
    output_split: str
    image_archive_uri: str
    image_dir: Path

    def __post_init__(self) -> None:
        for field_name in (
            "source_id",
            "output_split",
            "image_archive_uri",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a nonempty string.")
        if not isinstance(self.image_dir, Path) or not str(self.image_dir).strip():
            raise ValueError("image_dir must be a nonempty path.")


@dataclass(frozen=True)
class ReasoningVqaMaterializationResult:
    rows: list[dict[str, Any]]
    source_id: str
    output_split: str
    input_rows: int
    output_rows: int
    hop_counts: dict[int, int]


def materialize_reasonvqa_source(
    *,
    path_records: list[dict[str, Any]],
    config: dict[str, Any],
    source: ReasoningVqaSourceSpec,
    recipe: str,
    generator_prompt_version: str,
    schema_version: str,
    params: dict[str, Any],
    row_generator: Callable[..., list[dict[str, Any]]] | None = None,
    row_binder: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> ReasoningVqaMaterializationResult:
    source_config = deepcopy(config)
    source_config.update(
        {
            "image_source": source.source_id,
            "split": source.output_split,
            "image_dir": str(source.image_dir),
            "image_archive_uri": source.image_archive_uri,
        }
    )
    generator = row_generator or generate_reasonvqa_rows_from_wikidata_paths
    rows = generator(
        path_records=path_records,
        config=source_config,
        recipe=recipe,
        generator_prompt_version=generator_prompt_version,
        schema_version=schema_version,
        params=params,
    )
    if row_binder is not None:
        rows = row_binder(rows)

    return ReasoningVqaMaterializationResult(
        rows=rows,
        source_id=source.source_id,
        output_split=source.output_split,
        input_rows=len(path_records),
        output_rows=len(rows),
        hop_counts=dict(sorted(Counter(row["hop"] for row in rows).items())),
    )


__all__ = [
    "ReasoningVqaMaterializationResult",
    "ReasoningVqaSourceSpec",
    "materialize_reasonvqa_source",
]

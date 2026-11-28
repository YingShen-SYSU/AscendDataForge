from __future__ import annotations

from pathlib import Path


INATURALIST_SPLITS = ("val", "train_mini", "public_test")
DEFAULT_INTERMEDIATE_OUTPUT_DIR = Path("data/inaturalist_root_concepts")
DEFAULT_REASONVQA_OUTPUT_DIR = Path(
    "/data/wenjt/reasoningVQA/inaturalist_reasonvqa_audit_200"
)


def split_prefixed_output_dir(output_dir: Path | str, split: str) -> Path:
    path = Path(output_dir)
    return path.parent / split / path.name


def default_intermediate_dir(split: str) -> Path:
    return split_prefixed_output_dir(DEFAULT_INTERMEDIATE_OUTPUT_DIR, split)


def default_intermediate_path(split: str, filename: str) -> Path:
    return default_intermediate_dir(split) / filename


def default_reasonvqa_output_dir(split: str) -> Path:
    return split_prefixed_output_dir(DEFAULT_REASONVQA_OUTPUT_DIR, split)

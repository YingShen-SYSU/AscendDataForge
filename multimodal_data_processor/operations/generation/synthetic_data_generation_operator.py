from __future__ import annotations

from typing import Any, Dict, Optional

from .generation_operator import GenerationOperation
from .recipes import get_recipe_executor_class
from .synthetic_data_generation_params import (
    SUPPORTED_RECIPES,
)
from ...core.dataset import MultimodalDataset


class SyntheticDataGenerationOperation(GenerationOperation):
    """Recipe-driven synthetic multimodal data generation entry point."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self.recipe = self._normalize_recipe(self.params.get("recipe"))
        if self.recipe not in SUPPORTED_RECIPES:
            supported = ", ".join(sorted(SUPPORTED_RECIPES))
            raise ValueError(
                f"Unsupported synthetic data recipe: {self.recipe}. "
                f"Supported recipes: {supported}"
            )

        recipe_config = self.params.get("recipe_config") or {}
        if not isinstance(recipe_config, dict):
            raise ValueError("SyntheticDataGenerationOperation: recipe_config must be a dict.")
        self.recipe_config = dict(recipe_config)
        self.schema_version = str(self.params.get("schema_version") or "synthetic-data-v1")
        self.params.setdefault("schema_version", self.schema_version)
        self.generator_prompt_version = str(
            self.params.get("generator_prompt_version") or "v1"
        )
        self.params.setdefault("generator_prompt_version", self.generator_prompt_version)
        self.provenance_key = self.params.get("provenance_key", "provenance")
        self.params.setdefault("provenance_key", self.provenance_key)
        self.quality_scores_key = self.params.get("quality_scores_key", "quality_scores")
        self.params.setdefault("quality_scores_key", self.quality_scores_key)
        self.evidence_refs_key = self.params.get("evidence_refs_key", "evidence_refs")
        self.params.setdefault("evidence_refs_key", self.evidence_refs_key)
        self.audit_status_key = self.params.get("audit_status_key", "audit_status")
        self.params.setdefault("audit_status_key", self.audit_status_key)
        self.on_error = str(self.params.get("on_error", "raise")).lower()
        if self.on_error not in {"raise", "mark_failed"}:
            raise ValueError("SyntheticDataGenerationOperation: on_error must be raise or mark_failed.")
        self.params["on_error"] = self.on_error
        self.max_retries = int(self.params.get("max_retries", 0) or 0)
        self.params.setdefault("max_retries", self.max_retries)
        self.caption_cache: dict[str, Any] = {}
        self._recipe_executor = get_recipe_executor_class(self.recipe)(self)

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        if dataset is None:
            raise ValueError("SyntheticDataGenerationOperation requires an input dataset.")
        return self._recipe_executor.execute(dataset)

    @staticmethod
    def _normalize_recipe(value: Any) -> str:
        return str(value or "dense_caption").strip().lower()

from __future__ import annotations

from .base import BaseSyntheticRecipeExecutor
from .dense_caption import DenseCaptionRecipeExecutor
from .inaturalist_image_qa import InaturalistImageQaRecipeExecutor
from .knowledge_reasoning_vqa import KnowledgeReasoningVqaRecipeExecutor
from .videoespresso_reasoning_qa import VideoEspressoReasoningQaRecipeExecutor
from .video_temporal_qa import VideoTemporalQaRecipeExecutor

RECIPE_EXECUTOR_CLASSES = {
    "dense_caption": DenseCaptionRecipeExecutor,
    "inaturalist_image_qa": InaturalistImageQaRecipeExecutor,
    "knowledge_reasoning_vqa": KnowledgeReasoningVqaRecipeExecutor,
    "videoespresso_reasoning_qa": VideoEspressoReasoningQaRecipeExecutor,
    "video_temporal_qa": VideoTemporalQaRecipeExecutor,
}


def get_recipe_executor_class(recipe: str) -> type[BaseSyntheticRecipeExecutor]:
    try:
        return RECIPE_EXECUTOR_CLASSES[recipe]
    except KeyError as exc:
        supported = ", ".join(sorted(RECIPE_EXECUTOR_CLASSES))
        raise ValueError(
            f"Unsupported synthetic data recipe: {recipe}. Supported recipes: {supported}"
        ) from exc


__all__ = [
    "BaseSyntheticRecipeExecutor",
    "DenseCaptionRecipeExecutor",
    "InaturalistImageQaRecipeExecutor",
    "KnowledgeReasoningVqaRecipeExecutor",
    "VideoEspressoReasoningQaRecipeExecutor",
    "VideoTemporalQaRecipeExecutor",
    "get_recipe_executor_class",
]

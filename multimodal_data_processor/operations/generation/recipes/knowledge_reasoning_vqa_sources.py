from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
from types import MappingProxyType
from typing import Any


_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
_WIKIDATA_QID_PATTERN = re.compile(r"Q[0-9]+")


def _normalized_nonempty_string(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string.")
    return value.strip()


def _freeze(value: Any, path: str) -> Any:
    if isinstance(value, Mapping):
        frozen = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(
                    f"{path} has unsupported annotation key type: "
                    f"{type(key).__name__}; mapping keys must be str."
                )
            frozen[key] = _freeze(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    value_type = type(value)
    if value is None or value_type is str:
        return value
    if value_type is bool:
        return value
    if value_type is int:
        return value
    if value_type is float:
        if not math.isfinite(value):
            raise ValueError(
                f"{path} has invalid float annotation value: must be finite."
            )
        return value
    raise TypeError(
        f"{path} has unsupported annotation value type: "
        f"{value_type.__name__}."
    )


@dataclass(frozen=True)
class SceneGraphEdge:
    relationship_id: str
    subject_id: str
    predicate: str
    object_id: str

    def __post_init__(self) -> None:
        for field_name in (
            "relationship_id",
            "subject_id",
            "predicate",
            "object_id",
        ):
            object.__setattr__(
                self,
                field_name,
                _normalized_nonempty_string(getattr(self, field_name), field_name),
            )


@dataclass(frozen=True)
class EntityLinkEvidence:
    method: str
    source_value: str
    normalized_value: str
    wikidata_qid: str

    def __post_init__(self) -> None:
        for field_name in (
            "method",
            "source_value",
            "normalized_value",
            "wikidata_qid",
        ):
            object.__setattr__(
                self,
                field_name,
                _normalized_nonempty_string(getattr(self, field_name), field_name),
            )
        if _WIKIDATA_QID_PATTERN.fullmatch(self.wikidata_qid) is None:
            raise ValueError("wikidata_qid must match Q followed by digits.")


@dataclass(frozen=True)
class CanonicalVisualRoot:
    source_id: str
    image_id: str
    image_url: str
    image_path: str
    image_sha256: str
    image_width: int
    image_height: int
    image_attribution: Mapping[str, Any]
    visual_anchor: Mapping[str, Any]
    scene_graph_path: tuple[SceneGraphEdge, ...]
    root_entity_id: str
    root_entity_label: str
    linking_evidence: EntityLinkEvidence
    source_annotation: Mapping[str, Any]

    def __post_init__(self) -> None:
        normalized_strings = {
            field_name: _normalized_nonempty_string(
                getattr(self, field_name),
                field_name,
            )
            for field_name in (
                "source_id",
                "image_id",
                "image_url",
                "image_path",
                "image_sha256",
                "root_entity_id",
                "root_entity_label",
            )
        }
        source_id = normalized_strings["source_id"]
        image_sha256 = normalized_strings["image_sha256"]
        if _SHA256_PATTERN.fullmatch(image_sha256) is None:
            raise ValueError("image_sha256 must be 64 hexadecimal characters.")
        root_entity_id = normalized_strings["root_entity_id"]
        if _WIKIDATA_QID_PATTERN.fullmatch(root_entity_id) is None:
            raise ValueError("root_entity_id must match Q followed by digits.")
        for field_name in ("image_width", "image_height"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")

        scene_graph_path = tuple(self.scene_graph_path)
        if not all(isinstance(edge, SceneGraphEdge) for edge in scene_graph_path):
            raise ValueError(
                "scene_graph_path must contain only SceneGraphEdge values."
            )
        if source_id == "gldv2" and scene_graph_path:
            raise ValueError("gldv2 source cannot have a nonempty scene_graph_path.")
        if not isinstance(self.linking_evidence, EntityLinkEvidence):
            raise ValueError("linking_evidence must be an EntityLinkEvidence value.")
        if root_entity_id != self.linking_evidence.wikidata_qid:
            raise ValueError(
                "root_entity_id must match linking_evidence.wikidata_qid."
            )
        for field_name in (
            "image_attribution",
            "visual_anchor",
            "source_annotation",
        ):
            if not isinstance(getattr(self, field_name), Mapping):
                raise ValueError(f"{field_name} must be a mapping.")

        for field_name, value in normalized_strings.items():
            object.__setattr__(self, field_name, value)
        object.__setattr__(self, "image_sha256", image_sha256.lower())
        object.__setattr__(
            self,
            "image_attribution",
            _freeze(self.image_attribution, "image_attribution"),
        )
        object.__setattr__(
            self,
            "visual_anchor",
            _freeze(self.visual_anchor, "visual_anchor"),
        )
        object.__setattr__(self, "scene_graph_path", scene_graph_path)
        object.__setattr__(
            self,
            "source_annotation",
            _freeze(self.source_annotation, "source_annotation"),
        )


def hop_components(
    root: CanonicalVisualRoot,
    knowledge_hops: int,
) -> dict[str, int]:
    if (
        isinstance(knowledge_hops, bool)
        or not isinstance(knowledge_hops, int)
        or knowledge_hops < 0
    ):
        raise ValueError("knowledge_hops must be a nonnegative integer.")
    scene_graph_hops = len(root.scene_graph_path)
    return {
        "scene_graph_hops": scene_graph_hops,
        "knowledge_hops": knowledge_hops,
        "total_hops": scene_graph_hops + knowledge_hops,
    }


__all__ = [
    "CanonicalVisualRoot",
    "EntityLinkEvidence",
    "SceneGraphEdge",
    "hop_components",
]

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Callable, TextIO

from .knowledge_reasoning_vqa_sources import (
    CanonicalVisualRoot,
    EntityLinkEvidence,
    SceneGraphEdge,
)


_NOUN_SYNSET = re.compile(r"[^.\s]+\.n\.\d{2}")
_WORDNET_ID = re.compile(r"[0-9]{8}-n")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_JSON_NUMBER_CHARS = 128
_REJECTION_KEYS = (
    "invalid_synset",
    "bbox",
    "dangling_reference",
    "invalid_mapping",
    "missing_context",
)


class VgAnnotationError(ValueError):
    """Raised when Visual Genome annotations cannot be trusted."""


def _freeze(value: Any, path: str) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise VgAnnotationError(f"{path} mapping keys must be strings.")
            result[key] = _freeze(item, f"{path}.{key}")
        return MappingProxyType(result)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}[{index}]") for index, item in enumerate(value))
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise VgAnnotationError(
        f"{path} contains unsupported annotation type {type(value).__name__}."
    )


def _nonempty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VgAnnotationError(f"{field_name} must be a nonempty string.")
    return value.strip()


def _exact_int(value: Any, field_name: str, *, positive: bool = False) -> int:
    if type(value) is not int or (positive and value <= 0):
        qualifier = "positive " if positive else ""
        raise VgAnnotationError(f"{field_name} must be an exact {qualifier}integer.")
    return value


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise VgAnnotationError(f"{field_name} must be a mapping.")
    if any(type(key) is not str for key in value):
        raise VgAnnotationError(f"{field_name} mapping keys must be strings.")
    return value


def _strict_list(value: Any, field_name: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise VgAnnotationError(f"{field_name} must be a list.")
    return value


def _bbox_from_object(value: Mapping[str, Any]) -> dict[str, int]:
    width_key = "w" if "w" in value else "width"
    height_key = "h" if "h" in value else "height"
    return {
        "x": value.get("x"),
        "y": value.get("y"),
        "width": value.get(width_key),
        "height": value.get(height_key),
    }


def valid_bbox(
    bbox: Mapping[str, Any],
    image_width: int,
    image_height: int,
) -> bool:
    if (
        type(image_width) is not int
        or type(image_height) is not int
        or image_width <= 0
        or image_height <= 0
    ):
        raise VgAnnotationError("image dimensions must be positive exact integers.")
    if not isinstance(bbox, Mapping):
        return False
    width_key = "w" if "w" in bbox else "width"
    height_key = "h" if "h" in bbox else "height"
    values = (bbox.get("x"), bbox.get("y"), bbox.get(width_key), bbox.get(height_key))
    if any(type(value) is not int for value in values):
        return False
    x, y, width, height = values
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        return False
    if x + width > image_width or y + height > image_height:
        return False
    return width * height >= image_width * image_height * 0.0025


def _json_number_prefix_state(value: str) -> str:
    """Return complete, incomplete, or invalid for a JSON number prefix."""
    index = 0
    if value.startswith("-"):
        index = 1
        if index == len(value):
            return "incomplete"
    if index >= len(value):
        return "incomplete"
    if value[index] == "0":
        index += 1
        if index < len(value) and value[index].isdigit():
            return "invalid"
    elif value[index] in "123456789":
        index += 1
        while index < len(value) and value[index].isdigit():
            index += 1
    else:
        return "invalid"
    if index < len(value) and value[index] == ".":
        index += 1
        digit_start = index
        while index < len(value) and value[index].isdigit():
            index += 1
        if index == digit_start:
            return "incomplete" if index == len(value) else "invalid"
    if index < len(value) and value[index] in "eE":
        index += 1
        if index < len(value) and value[index] in "+-":
            index += 1
        digit_start = index
        while index < len(value) and value[index].isdigit():
            index += 1
        if index == digit_start:
            return "incomplete" if index == len(value) else "invalid"
    return "complete" if index == len(value) else "invalid"


@dataclass(frozen=True)
class VgCandidate:
    image_id: str
    url: str
    width: int
    height: int
    visual_anchor: Mapping[str, Any]
    scene_graph_path: tuple[SceneGraphEdge, ...]
    source_annotation: Mapping[str, Any]

    def __post_init__(self) -> None:
        image_id = _nonempty_string(self.image_id, "image_id")
        url = _nonempty_string(self.url, "url")
        width = _exact_int(self.width, "width", positive=True)
        height = _exact_int(self.height, "height", positive=True)
        if not isinstance(self.visual_anchor, Mapping):
            raise VgAnnotationError("visual_anchor must be a mapping.")
        if not isinstance(self.source_annotation, Mapping):
            raise VgAnnotationError("source_annotation must be a mapping.")
        edges = tuple(self.scene_graph_path)
        if not all(isinstance(edge, SceneGraphEdge) for edge in edges):
            raise VgAnnotationError("scene_graph_path must contain SceneGraphEdge values.")
        object.__setattr__(self, "image_id", image_id)
        object.__setattr__(self, "url", url)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "visual_anchor", _freeze(self.visual_anchor, "visual_anchor"))
        object.__setattr__(self, "scene_graph_path", edges)
        object.__setattr__(
            self,
            "source_annotation",
            _freeze(self.source_annotation, "source_annotation"),
        )


@dataclass(frozen=True)
class VgJoinResult:
    candidates: tuple[VgCandidate, ...]
    rejection_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        candidates = tuple(self.candidates)
        if not all(isinstance(candidate, VgCandidate) for candidate in candidates):
            raise VgAnnotationError("candidates must contain VgCandidate values.")
        counts = dict(self.rejection_counts)
        if any(type(key) is not str or type(value) is not int or value < 0 for key, value in counts.items()):
            raise VgAnnotationError("rejection_counts must map strings to nonnegative integers.")
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "rejection_counts", MappingProxyType(counts))


def iter_json_array(
    path_or_text_stream: str | Path | TextIO,
    chunk_size: int = 64 * 1024,
) -> Iterator[Any]:
    """Decode one top-level JSON array without unbounded reads."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise VgAnnotationError("chunk_size must be a positive exact integer.")
    if isinstance(path_or_text_stream, (str, Path)):
        context = open(path_or_text_stream, "r", encoding="utf-8")
    elif hasattr(path_or_text_stream, "read"):
        context = nullcontext(path_or_text_stream)
    else:
        raise VgAnnotationError("path_or_text_stream must be a path or text stream.")

    def reject_constant(value: str) -> None:
        raise VgAnnotationError(f"nonstandard JSON constant {value} is not allowed.")

    decoder = json.JSONDecoder(parse_constant=reject_constant)
    with context as stream:
        buffer = ""
        position = 0
        eof = False

        def read_more(*, compact: bool = True) -> None:
            nonlocal buffer, position, eof
            if eof:
                return
            if compact and position:
                buffer = buffer[position:]
                position = 0
            chunk = stream.read(chunk_size)
            if not isinstance(chunk, str):
                raise VgAnnotationError("JSON annotation stream must yield text chunks.")
            if chunk == "":
                eof = True
            else:
                buffer += chunk

        def skip_space() -> None:
            nonlocal position
            while position < len(buffer) and buffer[position].isspace():
                position += 1

        while True:
            read_more()
            skip_space()
            if position < len(buffer):
                break
            if eof:
                raise VgAnnotationError("expected one top-level JSON array.")
        if buffer[position] == "\ufeff":
            position += 1
            while True:
                skip_space()
                if position < len(buffer) or eof:
                    break
                read_more()
        if position >= len(buffer) or buffer[position] != "[":
            raise VgAnnotationError("expected one top-level JSON array.")
        position += 1
        expecting_value = True
        allow_close = True

        while True:
            while True:
                skip_space()
                if position < len(buffer) or eof:
                    break
                read_more()
            if position >= len(buffer):
                raise VgAnnotationError("truncated JSON array.")
            if expecting_value and buffer[position] == "]":
                if not allow_close:
                    raise VgAnnotationError("invalid JSON array value.")
                position += 1
                break
            if not expecting_value:
                marker = buffer[position]
                if marker == ",":
                    position += 1
                    expecting_value = True
                    allow_close = False
                    continue
                if marker == "]":
                    position += 1
                    break
                raise VgAnnotationError("invalid JSON array delimiter.")
            if buffer[position] == ",":
                raise VgAnnotationError("invalid JSON array value.")

            while True:
                try:
                    item, end = decoder.raw_decode(buffer, position)
                except VgAnnotationError:
                    raise
                except json.JSONDecodeError as exc:
                    if not eof:
                        read_more()
                        continue
                    if exc.msg.startswith("Unterminated") or exc.pos >= len(buffer) - 1:
                        raise VgAnnotationError("truncated JSON array.") from exc
                    raise VgAnnotationError("invalid JSON array value.") from exc
                except ValueError as exc:
                    raise VgAnnotationError(
                        f"invalid or overlong JSON value: {exc}"
                    ) from exc
                if (
                    type(item) in {int, float}
                    and end - position > _MAX_JSON_NUMBER_CHARS
                ):
                    raise VgAnnotationError("invalid or overlong JSON number.")
                lookahead = end
                while lookahead < len(buffer) and buffer[lookahead].isspace():
                    lookahead += 1
                if lookahead == len(buffer) and not eof:
                    read_more(compact=False)
                    # Decode again so a number split across chunks is not accepted early.
                    continue
                if lookahead < len(buffer) and buffer[lookahead] not in ",]":
                    token_end = lookahead
                    while (
                        token_end < len(buffer)
                        and not buffer[token_end].isspace()
                        and buffer[token_end] not in ",]"
                    ):
                        token_end += 1
                    number_token = buffer[position:token_end]
                    number_state = (
                        _json_number_prefix_state(number_token)
                        if type(item) in {int, float}
                        else "invalid"
                    )
                    if (
                        number_state == "incomplete"
                        and token_end == len(buffer)
                        and len(number_token) <= _MAX_JSON_NUMBER_CHARS
                        and not eof
                    ):
                        read_more(compact=False)
                        continue
                    if number_state == "incomplete":
                        raise VgAnnotationError("invalid or overlong JSON number.")
                    raise VgAnnotationError("invalid JSON array delimiter.")
                break
            position = end
            expecting_value = False
            allow_close = True
            yield item

        while True:
            skip_space()
            if position < len(buffer):
                raise VgAnnotationError("trailing content after top-level JSON array.")
            if eof:
                return
            read_more()


def _index_objects(objects: Sequence[Any]) -> dict[int, Mapping[str, Any]]:
    indexed: dict[int, Mapping[str, Any]] = {}
    for index, raw in enumerate(objects):
        item = _mapping(raw, f"objects[{index}]")
        object_id = _exact_int(
            item.get("object_id"), f"objects[{index}].object_id", positive=True
        )
        if object_id in indexed:
            raise VgAnnotationError(f"duplicate object id {object_id}.")
        indexed[object_id] = item
    return indexed


def _relationship_endpoint(
    relationship: Mapping[str, Any],
    key: str,
    known_objects: Mapping[int, Mapping[str, Any]],
) -> int:
    endpoint = _mapping(relationship.get(key), f"relationship.{key}")
    object_id = _exact_int(
        endpoint.get("object_id"), f"relationship.{key}.object_id", positive=True
    )
    if object_id not in known_objects:
        raise VgAnnotationError(f"relationship references unknown object id {object_id}.")
    return object_id


def _validated_relationships(
    relationships: Sequence[Any],
    objects: Mapping[int, Mapping[str, Any]],
) -> list[tuple[int, Mapping[str, Any], int, int, str]]:
    validated: list[tuple[int, Mapping[str, Any], int, int, str]] = []
    seen: set[int] = set()
    for index, raw in enumerate(relationships):
        item = _mapping(raw, f"relationships[{index}]")
        relationship_id = _exact_int(
            item.get("relationship_id"),
            f"relationships[{index}].relationship_id",
            positive=True,
        )
        if relationship_id in seen:
            raise VgAnnotationError(f"duplicate relationship id {relationship_id}.")
        seen.add(relationship_id)
        subject_id = _relationship_endpoint(item, "subject", objects)
        object_id = _relationship_endpoint(item, "object", objects)
        predicate = _nonempty_string(item.get("predicate"), "relationship.predicate")
        if subject_id == object_id:
            raise VgAnnotationError(
                f"relationship {relationship_id} cannot relate an object to itself."
            )
        validated.append((relationship_id, item, subject_id, object_id, predicate))
    return sorted(validated, key=lambda value: value[0])


def _aliases(anchor: Mapping[str, Any], synset: str) -> tuple[tuple[str, ...], str]:
    names_raw = _strict_list(anchor.get("names"), "anchor.names")
    names = tuple(_nonempty_string(name, "anchor.names item") for name in names_raw)
    if not names:
        raise VgAnnotationError("anchor.names must not be empty.")
    label = synset.rsplit(".n.", 1)[0].replace("_", " ")
    return names, label


def _normalized_tokens(text: str) -> tuple[str, ...]:
    return tuple(token.casefold() for token in _TOKEN.findall(text))


def _contains_alias(text: str, aliases: Sequence[str]) -> bool:
    haystack = _normalized_tokens(text)
    for alias in aliases:
        needle = _normalized_tokens(alias)
        if needle and any(
            haystack[index : index + len(needle)] == needle
            for index in range(len(haystack) - len(needle) + 1)
        ):
            return True
    return False


def _qa_entity_object_ids(
    entity: Mapping[str, Any],
    text: str,
    objects: Mapping[int, Mapping[str, Any]],
) -> tuple[int, ...]:
    entity_name = _nonempty_string(entity.get("entity_name"), "qa entity.entity_name")
    synset_name = _nonempty_string(entity.get("synset_name"), "qa entity.synset_name")
    if _NOUN_SYNSET.fullmatch(synset_name) is None:
        raise VgAnnotationError("qa entity.synset_name must be a canonical noun synset.")
    start = _exact_int(entity.get("entity_idx_start"), "qa entity.entity_idx_start")
    end = _exact_int(entity.get("entity_idx_end"), "qa entity.entity_idx_end")
    if start < 0 or end <= start or end > len(text) or text[start:end] != entity_name:
        raise VgAnnotationError("qa entity span must exactly match its question or answer text.")

    matches: list[int] = []
    for object_id, candidate in objects.items():
        raw_names = candidate.get("names", ())
        raw_synsets = candidate.get("synsets", ())
        names = (
            tuple(
                name.strip().casefold()
                for name in raw_names
                if isinstance(name, str) and name.strip()
            )
            if isinstance(raw_names, (list, tuple))
            else ()
        )
        synsets = raw_synsets if isinstance(raw_synsets, (list, tuple)) else ()
        if entity_name.strip().casefold() in names and synset_name in synsets:
            matches.append(object_id)
    return tuple(matches) if len(matches) == 1 else ()


def _structured_reference_ids(
    item: Mapping[str, Any],
    *,
    kind: str,
    objects: Mapping[int, Mapping[str, Any]],
) -> tuple[bool, tuple[int, ...]]:
    reference_keys = ["object_ids"]
    if kind == "region":
        reference_keys.append("objects")
    else:
        reference_keys.extend(("question_objects", "answer_objects"))
    structured = any(key in item for key in reference_keys)
    reference_ids: list[int] = []
    for key in reference_keys:
        if key not in item:
            continue
        text_key = "question" if key == "question_objects" else "answer"
        for reference in _strict_list(item[key], f"{kind}.{key}"):
            if isinstance(reference, Mapping) and "object_id" not in reference:
                if kind != "qa" or key not in {"question_objects", "answer_objects"}:
                    raise VgAnnotationError(f"{kind}.{key} entity requires object_id.")
                reference_ids.extend(
                    _qa_entity_object_ids(reference, item[text_key], objects)
                )
                continue
            value = reference.get("object_id") if isinstance(reference, Mapping) else reference
            reference_ids.append(
                _exact_int(value, f"{kind}.{key} object_id", positive=True)
            )
    unknown = next((value for value in reference_ids if value not in objects), None)
    if unknown is not None:
        raise VgAnnotationError(f"{kind} references unknown object id {unknown}.")
    return structured, tuple(reference_ids)


def _related_text_annotations(
    values: Sequence[Any],
    *,
    kind: str,
    object_id: int,
    objects: Mapping[int, Mapping[str, Any]],
    image_width: int,
    image_height: int,
) -> tuple[Mapping[str, Any], ...]:
    id_key = "region_id" if kind == "region" else "qa_id"
    text_keys = ("phrase",) if kind == "region" else ("question", "answer")
    seen: set[int] = set()
    related: list[Mapping[str, Any]] = []
    for index, raw in enumerate(values):
        item = _mapping(raw, f"{kind}s[{index}]")
        annotation_id = _exact_int(
            item.get(id_key), f"{kind}s[{index}].{id_key}", positive=True
        )
        if annotation_id in seen:
            raise VgAnnotationError(f"duplicate {kind} id {annotation_id}.")
        seen.add(annotation_id)
        texts = tuple(_nonempty_string(item.get(key), f"{kind}.{key}") for key in text_keys)
        if "image_id" in item:
            _exact_int(item["image_id"], f"{kind}.image_id", positive=True)

        structured, reference_ids = _structured_reference_ids(
            item, kind=kind, objects=objects
        )
        if structured:
            is_related = object_id in reference_ids
        else:
            matched_ids: list[int] = []
            for candidate_id, candidate_object in objects.items():
                raw_names = candidate_object.get("names", ())
                candidate_aliases = tuple(
                    name.strip()
                    for name in raw_names
                    if isinstance(name, str) and name.strip()
                ) if isinstance(raw_names, (list, tuple)) else ()
                if candidate_aliases and any(
                    _contains_alias(text, candidate_aliases) for text in texts
                ):
                    matched_ids.append(candidate_id)
            bound_ids = matched_ids
            if len(matched_ids) > 1 and kind == "region":
                region_bbox = _bbox_from_object(item)
                if valid_bbox(region_bbox, image_width, image_height):
                    x = region_bbox["x"]
                    y = region_bbox["y"]
                    right = x + region_bbox["width"]
                    bottom = y + region_bbox["height"]
                    contained = []
                    for candidate_id in matched_ids:
                        candidate_bbox = _bbox_from_object(objects[candidate_id])
                        if not valid_bbox(candidate_bbox, image_width, image_height):
                            continue
                        if (
                            candidate_bbox["x"] >= x
                            and candidate_bbox["y"] >= y
                            and candidate_bbox["x"] + candidate_bbox["width"] <= right
                            and candidate_bbox["y"] + candidate_bbox["height"] <= bottom
                        ):
                            contained.append(candidate_id)
                    bound_ids = contained if len(contained) == 1 else []
                else:
                    bound_ids = []
            elif len(matched_ids) != 1:
                bound_ids = []
            is_related = object_id in bound_ids
        if is_related:
            related.append(dict(item))
    return tuple(sorted(related, key=lambda value: value[id_key]))


def build_vg_candidate(
    image: Mapping[str, Any],
    objects: Sequence[Any],
    relationships: Sequence[Any],
    regions: Sequence[Any],
    qas: Sequence[Any],
    anchor_object_id: int,
) -> VgCandidate:
    image = _mapping(image, "image")
    image_id = _exact_int(image.get("image_id"), "image.image_id", positive=True)
    url = _nonempty_string(image.get("url"), "image.url")
    width = _exact_int(image.get("width"), "image.width", positive=True)
    height = _exact_int(image.get("height"), "image.height", positive=True)
    anchor_object_id = _exact_int(anchor_object_id, "anchor_object_id", positive=True)
    indexed_objects = _index_objects(_strict_list(objects, "objects"))
    if anchor_object_id not in indexed_objects:
        raise VgAnnotationError(f"anchor references unknown object id {anchor_object_id}.")
    validated_relationships = _validated_relationships(
        _strict_list(relationships, "relationships"), indexed_objects
    )
    anchor = indexed_objects[anchor_object_id]
    synsets = _strict_list(anchor.get("synsets"), "anchor.synsets")
    if (
        len(synsets) != 1
        or not isinstance(synsets[0], str)
        or _NOUN_SYNSET.fullmatch(synsets[0].strip()) is None
    ):
        raise VgAnnotationError("anchor must have exactly one canonical noun synset (*.n.NN).")
    synset = synsets[0].strip()
    names, label = _aliases(anchor, synset)
    bbox = _bbox_from_object(anchor)
    if not valid_bbox(bbox, width, height):
        raise VgAnnotationError("anchor bbox is invalid or too small.")

    direct_raw: list[dict[str, Any]] = []
    all_edges: list[SceneGraphEdge] = []
    for relationship_id, raw, subject_id, object_id, predicate in validated_relationships:
        if anchor_object_id not in (subject_id, object_id):
            continue
        subject_bbox = _bbox_from_object(indexed_objects[subject_id])
        object_bbox = _bbox_from_object(indexed_objects[object_id])
        if not valid_bbox(subject_bbox, width, height) or not valid_bbox(object_bbox, width, height):
            raise VgAnnotationError(f"relationship {relationship_id} endpoint bbox is invalid.")
        enriched = dict(raw)
        enriched.update(
            {
                "subject_bbox": subject_bbox,
                "object_bbox": object_bbox,
                "direction": (
                    "subject_to_object" if anchor_object_id == subject_id else "object_to_subject"
                ),
                "anchor_object_id": anchor_object_id,
                "referenced_object_id": object_id if anchor_object_id == subject_id else subject_id,
            }
        )
        direct_raw.append(enriched)
        all_edges.append(
            SceneGraphEdge(
                relationship_id=str(relationship_id),
                subject_id=str(subject_id),
                predicate=predicate,
                object_id=str(object_id),
            )
        )

    related_regions = _related_text_annotations(
        _strict_list(regions, "regions"),
        kind="region",
        object_id=anchor_object_id,
        objects=indexed_objects,
        image_width=width,
        image_height=height,
    )
    related_qas = _related_text_annotations(
        _strict_list(qas, "qas"),
        kind="qa",
        object_id=anchor_object_id,
        objects=indexed_objects,
        image_width=width,
        image_height=height,
    )
    if not all_edges and not related_regions and not related_qas:
        raise VgAnnotationError("anchor has missing context.")

    def edge_context_score(raw_relationship: Mapping[str, Any]) -> tuple[int, int]:
        referenced_object_id = raw_relationship["referenced_object_id"]
        referenced_object = indexed_objects[referenced_object_id]
        raw_endpoint_names = referenced_object.get("names", ())
        endpoint_names = (
            tuple(
                name.strip()
                for name in raw_endpoint_names
                if isinstance(name, str) and name.strip()
            )
            if isinstance(raw_endpoint_names, (list, tuple))
            else ()
        )
        coverage = 0
        for annotation in (*related_regions, *related_qas):
            structured_references: list[int] = []
            has_structured_references = False
            for key in ("object_ids", "objects", "question_objects", "answer_objects"):
                references = annotation.get(key)
                if not isinstance(references, (list, tuple)):
                    continue
                has_structured_references = True
                structured_references.extend(
                    reference.get("object_id")
                    if isinstance(reference, Mapping)
                    else reference
                    for reference in references
                )
            if has_structured_references:
                coverage += int(referenced_object_id in structured_references)
                continue
            texts = tuple(
                annotation[key]
                for key in ("phrase", "question", "answer")
                if isinstance(annotation.get(key), str)
            )
            coverage += int(
                bool(endpoint_names)
                and any(_contains_alias(text, endpoint_names) for text in texts)
            )
        return (-coverage, raw_relationship["relationship_id"])

    selected_edges: tuple[SceneGraphEdge, ...] = ()
    if all_edges:
        selected_index = min(
            range(len(direct_raw)),
            key=lambda index: edge_context_score(direct_raw[index]),
        )
        selected_edges = (all_edges[selected_index],)

    visual_anchor = {
        "object_id": anchor_object_id,
        "label": label,
        "names": names,
        "synset_name": synset,
        "bbox": bbox,
        "relationship_ids": tuple(int(edge.relationship_id) for edge in all_edges),
        "region_ids": tuple(region["region_id"] for region in related_regions),
        "qa_ids": tuple(qa["qa_id"] for qa in related_qas),
    }
    source_annotation = {
        "image": dict(image),
        "anchor": dict(anchor),
        "direct_relationships": direct_raw,
        "regions": related_regions,
        "qas": related_qas,
    }
    return VgCandidate(
        image_id=str(image_id),
        url=url,
        width=width,
        height=height,
        visual_anchor=visual_anchor,
        scene_graph_path=selected_edges,
        source_annotation=source_annotation,
    )


def _collect_wrappers(
    values: Iterable[Any],
    retained: set[int],
    archive: str,
    list_keys: tuple[str, ...] | None,
    counts: dict[str, int],
) -> dict[int, Mapping[str, Any] | Sequence[Any]]:
    occurrences: dict[int, list[Mapping[str, Any]]] = {}
    for raw in values:
        if not isinstance(raw, Mapping):
            counts["invalid_mapping"] += 1
            continue
        try:
            image_id = _wrapper_image_id(raw, archive)
        except VgAnnotationError:
            counts["invalid_mapping"] += 1
            continue
        if image_id not in retained:
            continue
        occurrences.setdefault(image_id, []).append(raw)

    collected: dict[int, Mapping[str, Any] | Sequence[Any]] = {}
    for image_id, wrappers in occurrences.items():
        if len(wrappers) != 1:
            counts["invalid_mapping"] += 1
            continue
        raw = wrappers[0]
        if list_keys is None:
            collected[image_id] = raw
            continue
        present = [key for key in list_keys if key in raw]
        if len(present) != 1 or not isinstance(raw[present[0]], (list, tuple)):
            counts["invalid_mapping"] += 1
            continue
        collected[image_id] = raw[present[0]]
    return collected


def _wrapper_image_id(raw: Mapping[str, Any], archive: str) -> int:
    if archive in {"images", "objects", "relationships"}:
        return _exact_int(raw.get("image_id"), f"{archive}.image_id", positive=True)
    top_level_ids = []
    for key in ("id", "image_id"):
        if key in raw:
            top_level_ids.append(
                _exact_int(raw[key], f"{archive}.{key}", positive=True)
            )
    if len(set(top_level_ids)) > 1:
        raise VgAnnotationError(f"{archive} wrapper ids conflict.")
    top_level_id = top_level_ids[0] if top_level_ids else None
    if archive == "regions":
        if top_level_id is None:
            raise VgAnnotationError("regions wrapper requires id or image_id.")
        return top_level_id

    present = [key for key in ("qas", "question_answers") if key in raw]
    if len(present) != 1 or not isinstance(raw[present[0]], (list, tuple)):
        if top_level_id is not None:
            return top_level_id
        raise VgAnnotationError("questions wrapper requires qas.")
    inner_ids: list[int] = []
    all_have_inner_id = True
    for qa in raw[present[0]]:
        if not isinstance(qa, Mapping) or "image_id" not in qa:
            all_have_inner_id = False
            continue
        inner_ids.append(_exact_int(qa["image_id"], "qa.image_id", positive=True))
    if len(set(inner_ids)) > 1:
        raise VgAnnotationError("question inner image_ids conflict.")
    if top_level_id is not None:
        if inner_ids and inner_ids[0] != top_level_id:
            raise VgAnnotationError("question wrapper and inner image_id conflict.")
        return top_level_id
    if not raw[present[0]] or not all_have_inner_id or not inner_ids:
        raise VgAnnotationError(
            "questions without wrapper id require every qa.image_id."
        )
    return inner_ids[0]


def _filter_relationships(
    relationships: Sequence[Any],
    objects: Mapping[int, Mapping[str, Any]],
    image_width: int,
    image_height: int,
    counts: dict[str, int],
) -> tuple[Mapping[str, Any], ...]:
    occurrences: dict[int, list[Mapping[str, Any]]] = {}
    for index, raw in enumerate(relationships):
        if not isinstance(raw, Mapping):
            counts["invalid_mapping"] += 1
            continue
        try:
            relationship_id = _exact_int(
                raw.get("relationship_id"),
                f"relationships[{index}].relationship_id",
                positive=True,
            )
        except VgAnnotationError:
            counts["invalid_mapping"] += 1
            continue
        occurrences.setdefault(relationship_id, []).append(raw)

    valid: list[Mapping[str, Any]] = []
    for relationship_id in sorted(occurrences):
        rows = occurrences[relationship_id]
        if len(rows) != 1:
            counts["invalid_mapping"] += 1
            continue
        try:
            validated = _validated_relationships(rows, objects)[0]
            _, raw, subject_id, object_id, _ = validated
            if not valid_bbox(_bbox_from_object(objects[subject_id]), image_width, image_height):
                raise VgAnnotationError("relationship subject bbox is invalid.")
            if not valid_bbox(_bbox_from_object(objects[object_id]), image_width, image_height):
                raise VgAnnotationError("relationship object bbox is invalid.")
        except VgAnnotationError as exc:
            counts[_rejection_category(exc)] += 1
            continue
        valid.append(raw)
    return tuple(valid)


def _filter_qas(
    qas: Sequence[Any],
    objects: Mapping[int, Mapping[str, Any]],
    counts: dict[str, int],
) -> tuple[Mapping[str, Any], ...]:
    valid: list[Mapping[str, Any]] = []
    for index, raw in enumerate(qas):
        try:
            qa = _mapping(raw, f"qas[{index}]")
            _exact_int(qa.get("qa_id"), f"qas[{index}].qa_id", positive=True)
            _nonempty_string(qa.get("question"), f"qas[{index}].question")
            _nonempty_string(qa.get("answer"), f"qas[{index}].answer")
            if "image_id" in qa:
                _exact_int(qa["image_id"], f"qas[{index}].image_id", positive=True)
            _structured_reference_ids(qa, kind="qa", objects=objects)
        except VgAnnotationError:
            counts["invalid_mapping"] += 1
            continue
        valid.append(qa)
    return tuple(valid)


def _rejection_category(error: VgAnnotationError) -> str:
    message = str(error).casefold()
    if "unknown object id" in message:
        return "dangling_reference"
    if "noun synset" in message:
        return "invalid_synset"
    if "bbox" in message:
        return "bbox"
    if "missing context" in message:
        return "missing_context"
    return "invalid_mapping"


def join_vg_annotations(
    images: Iterable[Any],
    objects: Iterable[Any],
    relationships: Iterable[Any],
    regions: Iterable[Any],
    qas: Iterable[Any],
    *,
    retained_image_ids: set[int] | frozenset[int],
) -> VgJoinResult:
    if not isinstance(retained_image_ids, (set, frozenset)) or any(
        type(image_id) is not int or image_id <= 0 for image_id in retained_image_ids
    ):
        raise VgAnnotationError("retained_image_ids must be positive exact integers.")
    retained = set(retained_image_ids)
    counts = {key: 0 for key in _REJECTION_KEYS}
    image_index = _collect_wrappers(images, retained, "images", None, counts)
    object_index = _collect_wrappers(objects, retained, "objects", ("objects",), counts)
    relationship_index = _collect_wrappers(
        relationships, retained, "relationships", ("relationships",), counts
    )
    region_index = _collect_wrappers(
        regions, retained, "regions", ("regions",), counts
    )
    qa_index = _collect_wrappers(
        qas, retained, "questions", ("qas", "question_answers"), counts
    )

    candidates: list[VgCandidate] = []
    for image_id in sorted(retained):
        required = (
            image_index.get(image_id),
            object_index.get(image_id),
            relationship_index.get(image_id),
            region_index.get(image_id),
            qa_index.get(image_id),
        )
        if any(value is None for value in required):
            counts["invalid_mapping"] += 1
            continue
        image, image_objects, image_relationships, image_regions, image_qas = required
        assert isinstance(image, Mapping)
        assert isinstance(image_objects, Sequence)
        try:
            image_width = _exact_int(image.get("width"), "image.width", positive=True)
            image_height = _exact_int(image.get("height"), "image.height", positive=True)
            indexed = _index_objects(image_objects)
        except VgAnnotationError as exc:
            counts[_rejection_category(exc)] += 1
            continue
        filtered_relationships = _filter_relationships(
            image_relationships,
            indexed,
            image_width,
            image_height,
            counts,
        )
        filtered_qas = _filter_qas(image_qas, indexed, counts)
        for object_id in sorted(indexed):
            try:
                candidates.append(
                    build_vg_candidate(
                        image,
                        image_objects,
                        filtered_relationships,
                        image_regions,
                        filtered_qas,
                        object_id,
                    )
                )
            except VgAnnotationError as exc:
                counts[_rejection_category(exc)] += 1
    return VgJoinResult(tuple(candidates), counts)


def rank_vg_candidates(
    candidates: Iterable[VgCandidate],
    seed: int,
) -> tuple[VgCandidate, ...]:
    if type(seed) is not int:
        raise VgAnnotationError("seed must be an exact integer.")
    values = tuple(candidates)
    identities: set[tuple[str, int]] = set()
    for candidate in values:
        if not isinstance(candidate, VgCandidate):
            raise VgAnnotationError("candidates must contain VgCandidate values.")
        identity = (candidate.image_id, candidate.visual_anchor["object_id"])
        if identity in identities:
            raise VgAnnotationError(f"duplicate candidate identity {identity}.")
        identities.add(identity)

    def ranking_key(candidate: VgCandidate) -> tuple[int, int, int, str]:
        anchor = candidate.visual_anchor
        context_count = (
            len(anchor["relationship_ids"])
            + len(anchor["region_ids"])
            + len(anchor["qa_ids"])
        )
        reliability = len(anchor["names"])
        identity = f"{seed}:{candidate.image_id}:{anchor['object_id']}".encode("utf-8")
        return (
            -int(bool(candidate.scene_graph_path)),
            -context_count,
            -reliability,
            hashlib.sha256(identity).hexdigest(),
        )

    return tuple(sorted(values, key=ranking_key))


def candidate_to_visual_root(
    candidate: VgCandidate,
    linking_evidence: EntityLinkEvidence,
    *,
    synset_id_resolver: Callable[[str], str],
    image_path: str,
    image_sha256: str,
    image_attribution: Mapping[str, Any],
) -> CanonicalVisualRoot:
    if not isinstance(candidate, VgCandidate):
        raise VgAnnotationError("candidate must be a VgCandidate value.")
    if not isinstance(linking_evidence, EntityLinkEvidence):
        raise VgAnnotationError("linking_evidence must be EntityLinkEvidence.")
    if linking_evidence.source_value != candidate.visual_anchor["synset_name"]:
        raise VgAnnotationError(
            "linking_evidence.source_value must match the anchor synset_name."
        )
    if linking_evidence.method != "wordnet_p8814":
        raise VgAnnotationError(
            "Visual Genome linking evidence must use exact WordNet P8814 linking."
        )
    if _WORDNET_ID.fullmatch(linking_evidence.normalized_value) is None:
        raise VgAnnotationError(
            "linking_evidence.normalized_value must match eight digits followed by -n."
        )
    if not callable(synset_id_resolver):
        raise VgAnnotationError("synset_id_resolver must be callable.")
    try:
        resolved_synset_id = synset_id_resolver(candidate.visual_anchor["synset_name"])
    except (AttributeError, LookupError, TypeError, ValueError) as exc:
        raise VgAnnotationError(f"synset_id_resolver failed: {exc}") from exc
    if not isinstance(resolved_synset_id, str) or _WORDNET_ID.fullmatch(resolved_synset_id) is None:
        raise VgAnnotationError("synset_id_resolver must return an eight-digit noun ID.")
    if resolved_synset_id != linking_evidence.normalized_value:
        raise VgAnnotationError(
            "linking_evidence.normalized_value does not match the synset_id_resolver."
        )
    return CanonicalVisualRoot(
        source_id="visual_genome",
        image_id=candidate.image_id,
        image_url=candidate.url,
        image_path=image_path,
        image_sha256=image_sha256,
        image_width=candidate.width,
        image_height=candidate.height,
        image_attribution=image_attribution,
        visual_anchor=candidate.visual_anchor,
        scene_graph_path=candidate.scene_graph_path,
        root_entity_id=linking_evidence.wikidata_qid,
        root_entity_label=candidate.visual_anchor["label"],
        linking_evidence=linking_evidence,
        source_annotation=candidate.source_annotation,
    )


__all__ = [
    "VgAnnotationError",
    "VgCandidate",
    "VgJoinResult",
    "build_vg_candidate",
    "candidate_to_visual_root",
    "iter_json_array",
    "join_vg_annotations",
    "rank_vg_candidates",
    "valid_bbox",
]

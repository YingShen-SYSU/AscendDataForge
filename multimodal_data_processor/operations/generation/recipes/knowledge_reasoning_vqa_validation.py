"""Fail-closed quality validation and deterministic acceptance for ReasoningVQA."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Callable
import unicodedata

from PIL import Image


SOURCE_IDS = ("visual_genome", "gldv2")
VALIDATOR_VERSION = "reasoningvqa-quality-v1"
_QID = re.compile(r"Q[1-9][0-9]*")
_PID = re.compile(r"P[1-9][0-9]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER = re.compile(r"\{[^{}]+\}|<[^<>]+>|\[\[[^\]]+\]\]")
_PUNCTUATION = re.compile(r"[\s\-‐‑‒–—―_/\\.,;:!?]+")
_GENERIC_VG_TERMINALS = frozenset(
    {
        "group or class of living things",
        "organisms known by a particular common name",
        "taxon",
        "type",
    }
)
_UNSAFE_VG_SYNSETS = frozenset(
    {"material.n.01", "path.n.04", "toilet.n.01"}
)


class AcceptanceError(RuntimeError):
    """Raised when deterministic selection cannot satisfy the contract."""


@dataclass(frozen=True)
class SourceValidationPolicy:
    allowed_knowledge_routes: Mapping[int, tuple[tuple[str, ...], ...]]
    max_scene_graph_hops: int
    route_issue: str
    scene_limit_issue: str
    evidence_validator: Callable[..., None]
    scene_validator: Callable[..., None] | None = None

    def __post_init__(self) -> None:
        routes = {
            hop: tuple(tuple(route) for route in source_routes)
            for hop, source_routes in self.allowed_knowledge_routes.items()
        }
        if (
            set(routes) != {0, 1, 2, 3}
            or any(any(len(route) != hop for route in routes[hop]) for hop in routes)
            or type(self.max_scene_graph_hops) is not int
            or self.max_scene_graph_hops < 0
            or type(self.route_issue) is not str
            or not self.route_issue
            or type(self.scene_limit_issue) is not str
            or not self.scene_limit_issue
            or not callable(self.evidence_validator)
            or (self.scene_validator is not None and not callable(self.scene_validator))
        ):
            raise ValueError("source validation policy is invalid.")
        object.__setattr__(
            self,
            "allowed_knowledge_routes",
            MappingProxyType(routes),
        )


def _exact_positive(value: Any, name: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if type(value) is not int or value < minimum:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} exact integer.")
    return value


@dataclass(frozen=True)
class AcceptanceContract:
    source_ids: tuple[str, ...] = SOURCE_IDS
    images_per_source: int = 1000
    min_qa_per_source: int = 1200
    min_hop_counts: Mapping[int, int] | None = None
    max_qa_per_image: int = 3
    min_review_per_source_hop: int = 30
    test_mode: bool = False

    def __post_init__(self) -> None:
        if type(self.test_mode) is not bool:
            raise TypeError("test_mode must be an exact bool.")
        if (
            type(self.source_ids) is not tuple
            or not self.source_ids
            or len(set(self.source_ids)) != len(self.source_ids)
            or any(type(source) is not str or not source.strip() for source in self.source_ids)
        ):
            raise ValueError("source_ids must be unique nonempty strings.")
        images = _exact_positive(self.images_per_source, "images_per_source")
        minimum_qa = _exact_positive(self.min_qa_per_source, "min_qa_per_source")
        max_per_image = _exact_positive(self.max_qa_per_image, "max_qa_per_image")
        review = _exact_positive(
            self.min_review_per_source_hop,
            "min_review_per_source_hop",
            allow_zero=self.test_mode,
        )
        raw_hops = (
            {1: 250, 2: 250, 3: 50}
            if self.min_hop_counts is None
            else self.min_hop_counts
        )
        if not isinstance(raw_hops, Mapping) or set(raw_hops) != {1, 2, 3}:
            raise ValueError(
                "min_hop_counts must have exactly integer keys 1, 2, and 3."
            )
        hops: dict[int, int] = {}
        for hop in (1, 2, 3):
            hops[hop] = _exact_positive(
                raw_hops[hop], f"min_hop_counts[{hop}]", allow_zero=self.test_mode
            )
        if max_per_image != 3:
            raise ValueError("max_qa_per_image must be exactly 3.")
        if not self.test_mode:
            if images != 1000:
                raise ValueError("formal images_per_source must be exactly 1000.")
            if minimum_qa < 1200:
                raise ValueError("formal min_qa_per_source must be at least 1200.")
            for hop, minimum in {1: 250, 2: 250, 3: 50}.items():
                if hops[hop] < minimum:
                    raise ValueError(
                        f"formal min_hop_counts[{hop}] must be at least {minimum}."
                    )
            if review < 30:
                raise ValueError(
                    "formal min_review_per_source_hop must be at least 30."
                )
        object.__setattr__(self, "images_per_source", images)
        object.__setattr__(self, "min_qa_per_source", minimum_qa)
        object.__setattr__(self, "min_hop_counts", MappingProxyType(hops))
        object.__setattr__(self, "max_qa_per_image", max_per_image)
        object.__setattr__(self, "min_review_per_source_hop", review)


def normalized_choice(value: str) -> str:
    """Normalize display-only variation without collapsing distinct numbers."""
    if type(value) is not str or not value.strip():
        raise ValueError("choice must be a nonempty exact string.")
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = _PUNCTUATION.sub(" ", value)
    return " ".join(value.split())


def _mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _sequence(value: Any) -> Sequence[Any] | None:
    return value if isinstance(value, (list, tuple)) else None


def _nonempty(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def _safe_normalize(value: Any) -> str | None:
    try:
        return normalized_choice(value)
    except (TypeError, ValueError):
        return None


def _plain_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_copy(item) for item in value]
    return deepcopy(value)


def _manifest_record(
    row: Mapping[str, Any], source_hint: str | None = None
) -> dict[str, Any]:
    selected = _mapping(row.get("selected"))
    if selected is not None:
        source = source_hint or row.get("source") or row.get("source_id")
        return {
            "source": source,
            "image_id": selected.get("id"),
            "image_path": selected.get("path"),
            "image_url": selected.get("url"),
            "image_sha256": selected.get("sha256"),
            "image_width": selected.get("width"),
            "image_height": selected.get("height"),
            "image_attribution": row.get("image_attribution"),
            "annotation_evidence": row.get("annotation_evidence"),
            "linking_evidence": row.get("linking_evidence"),
        }
    return dict(row)


class ValidationContext:
    """Unique manifest index with one streaming checksum/decode per image."""

    def __init__(
        self,
        manifests: Iterable[Mapping[str, Any]]
        | Mapping[str, Iterable[Mapping[str, Any]]],
        *,
        root_dir: str | Path | None = None,
        source_policies: Mapping[str, SourceValidationPolicy] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir is not None else None
        policies = (
            DEFAULT_SOURCE_VALIDATION_POLICIES
            if source_policies is None
            else source_policies
        )
        if (
            not isinstance(policies, Mapping)
            or not policies
            or any(
                type(source) is not str
                or not source.strip()
                or not isinstance(policy, SourceValidationPolicy)
                for source, policy in policies.items()
            )
        ):
            raise ValueError("source_policies must map source IDs to policies.")
        self.source_policies = MappingProxyType(dict(policies))
        self._index: dict[tuple[str, str], Mapping[str, Any]] = {}
        self._manifest_issues: list[str] = []
        self._image_cache: dict[
            tuple[str, str],
            tuple[tuple[int, int, int, int], tuple[Any, ...], tuple[str, ...]],
        ] = {}
        if isinstance(manifests, Mapping):
            entries = (
                (source, row)
                for source in sorted(manifests)
                for row in manifests[source]
            )
        else:
            entries = ((None, row) for row in manifests)
        for source_hint, raw in entries:
            if not isinstance(raw, Mapping):
                self._manifest_issues.append("manifest_row_invalid")
                continue
            row = _manifest_record(raw, source_hint)
            source = row.get("source") or row.get("source_id")
            image_id = row.get("image_id") or row.get("id")
            if source not in self.source_policies or not _nonempty(image_id):
                self._manifest_issues.append("manifest_identity_invalid")
                continue
            key = (source, image_id.strip())
            if key in self._index:
                self._manifest_issues.append("manifest_duplicate_identity")
                continue
            self._index[key] = MappingProxyType(_plain_copy(row))

    @property
    def manifests(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._index[key] for key in sorted(self._index))

    @property
    def manifest_issues(self) -> tuple[str, ...]:
        return tuple(sorted(self._manifest_issues))

    def get(self, source: str, image_id: str) -> Mapping[str, Any] | None:
        return self._index.get((source, image_id))

    def _open_beneath_root(self, path_value: str) -> tuple[int | None, str | None]:
        if self.root_dir is None:
            return None, "image_validation_failed"
        raw_path = Path(path_value)
        if ".." in raw_path.parts:
            return None, "image_path_outside_root"
        candidate = raw_path if raw_path.is_absolute() else self.root_dir / raw_path
        candidate = Path(os.path.abspath(candidate))
        try:
            relative = candidate.relative_to(self.root_dir)
        except ValueError:
            return None, "image_path_outside_root"
        if not relative.parts or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            return None, "image_path_outside_root"
        directory_flags = os.O_RDONLY | os.O_DIRECTORY
        file_flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            directory_flags |= os.O_NOFOLLOW
            file_flags |= os.O_NOFOLLOW
        descriptors: list[int] = []
        try:
            current = os.open(self.root_dir, directory_flags)
            descriptors.append(current)
            for component in relative.parts[:-1]:
                current = os.open(component, directory_flags, dir_fd=current)
                descriptors.append(current)
            final = os.open(relative.parts[-1], file_flags, dir_fd=current)
            return final, None
        except OSError:
            return None, "image_validation_failed"
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    def verify_image(
        self, source: str, image_id: str, row: Mapping[str, Any]
    ) -> tuple[str, ...]:
        key = (source, image_id)
        issues: set[str] = set()
        manifest = self.get(source, image_id)
        if manifest is None:
            issues.add("manifest_image_missing")
            result = tuple(sorted(issues))
            return result
        path_value = manifest.get("image_path") or manifest.get("path")
        if not _nonempty(path_value):
            issues.add("image_path_missing")
            result = tuple(sorted(issues))
            return result
        descriptor, open_issue = self._open_beneath_root(path_value)
        if descriptor is None:
            return (open_issue or "image_validation_failed",)
        expected_state = (
            manifest.get("image_sha256") or manifest.get("sha256"),
            manifest.get("image_width", manifest.get("width")),
            manifest.get("image_height", manifest.get("height")),
            path_value,
        )
        try:
            before = os.fstat(descriptor)
            before_fingerprint = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
            )
            cached = self._image_cache.get(key)
            if cached is not None and cached[:2] == (
                before_fingerprint,
                expected_state,
            ):
                return cached[2]
            if before.st_size <= 0:
                issues.add("image_file_missing")
                result = tuple(sorted(issues))
                return result
            digest = hashlib.sha256()
            with os.fdopen(os.dup(descriptor), "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                try:
                    stream.seek(0)
                    with Image.open(stream) as image:
                        image.verify()
                    stream.seek(0)
                    with Image.open(stream) as image:
                        image.load()
                        decoded_size = image.size
                except Exception:  # Pillow exposes decoder-specific errors.
                    decoded_size = None
                    issues.add("image_decode_failed")
            after = os.fstat(descriptor)

            def fingerprint(stat: os.stat_result) -> tuple[int, int, int, int]:
                return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)

            if fingerprint(before) != fingerprint(after):
                issues.add("image_changed_during_validation")
            expected_sha = manifest.get("image_sha256") or manifest.get("sha256")
            if (
                type(expected_sha) is not str
                or _SHA256.fullmatch(expected_sha.lower()) is None
            ):
                issues.add("manifest_sha256_invalid")
            elif digest.hexdigest() != expected_sha.lower():
                issues.add("image_sha256_mismatch")
            if decoded_size is not None:
                expected_width = manifest.get("image_width", manifest.get("width"))
                expected_height = manifest.get("image_height", manifest.get("height"))
                if type(expected_width) is not int or type(expected_height) is not int:
                    issues.add("manifest_dimensions_invalid")
                elif decoded_size != (expected_width, expected_height):
                    issues.add("image_dimensions_mismatch")
        except (OSError, RuntimeError, ValueError):
            issues.add("image_validation_failed")
        finally:
            os.close(descriptor)
        result = tuple(sorted(issues))
        if "after" in locals():
            after_fingerprint = (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            )
            self._image_cache[key] = (after_fingerprint, expected_state, result)
        return result


def _same(value: Any, expected: Any) -> bool:
    return _plain_copy(value) == _plain_copy(expected)


def _validate_visual_genome_evidence(
    annotation: Mapping[str, Any] | None,
    link: Mapping[str, Any] | None,
    attribution: Mapping[str, Any] | None,
    issues: set[str],
) -> None:
    if annotation is None or link is None:
        issues.add("source_evidence_missing")
        return
    anchor = _mapping(annotation.get("anchor"))
    bbox = _mapping(anchor.get("bbox")) if anchor else None
    has_bbox = bool(
        anchor
        and (bbox is not None or all(key in anchor for key in ("x", "y", "w", "h")))
    )
    if not (
        anchor
        and anchor.get("object_id") is not None
        and _sequence(anchor.get("names"))
        and _sequence(anchor.get("synsets"))
        and has_bbox
        and _sequence(annotation.get("direct_relationships"))
        and _sequence(annotation.get("regions"))
        and _sequence(annotation.get("qas"))
    ):
        issues.add("visual_genome_annotation_incomplete")
    if link.get("method") != "wordnet_p8814":
        issues.add("visual_genome_link_method_invalid")


def _validate_gldv2_evidence(
    annotation: Mapping[str, Any] | None,
    link: Mapping[str, Any] | None,
    attribution: Mapping[str, Any] | None,
    issues: set[str],
) -> None:
    if annotation is None or link is None:
        issues.add("source_evidence_missing")
        return
    if not all(
        _mapping(annotation.get(key)) is not None
        for key in (
            "clean",
            "category",
            "train",
            "attribution",
            "provider_metadata",
        )
    ):
        issues.add("gldv2_annotation_incomplete")
    if link.get("method") != "commons_p373_or_sitelink":
        issues.add("gldv2_link_method_invalid")
    if attribution is None or not all(
        _nonempty(attribution.get(key))
        for key in ("author", "license", "source_url")
    ):
        issues.add("gldv2_attribution_incomplete")


def _relationship_endpoint_id(
    relationship: Mapping[str, Any], endpoint: str
) -> str | None:
    value = relationship.get(endpoint)
    if isinstance(value, Mapping):
        value = value.get("object_id")
    if value is None:
        value = relationship.get(f"{endpoint}_id")
    return None if value is None else str(value)


def _validate_visual_genome_scene_evidence(
    annotation: Mapping[str, Any] | None,
    scene_path: Sequence[Any],
    issues: set[str],
) -> None:
    if not scene_path:
        return
    if annotation is None:
        issues.add("visual_genome_scene_evidence_mismatch")
        return
    anchor = _mapping(annotation.get("anchor"))
    relationships = _sequence(annotation.get("direct_relationships")) or ()
    anchor_id = None if anchor is None else str(anchor.get("object_id"))
    for raw_edge in scene_path:
        edge = _mapping(raw_edge)
        if edge is None:
            issues.add("visual_genome_scene_evidence_mismatch")
            continue
        match = next(
            (
                relationship
                for raw_relationship in relationships
                if (relationship := _mapping(raw_relationship)) is not None
                and str(relationship.get("relationship_id"))
                == str(edge.get("relationship_id"))
            ),
            None,
        )
        if match is None:
            issues.add("visual_genome_scene_evidence_mismatch")
            continue
        subject_id = _relationship_endpoint_id(match, "subject")
        object_id = _relationship_endpoint_id(match, "object")
        direction = match.get("direction")
        referenced_id = (
            None
            if match.get("referenced_object_id") is None
            else str(match.get("referenced_object_id"))
        )
        direction_valid = (
            direction == "subject_to_object"
            and anchor_id == subject_id
            and referenced_id == object_id
        ) or (
            direction == "object_to_subject"
            and anchor_id == object_id
            and referenced_id == subject_id
        )
        if (
            not direction_valid
            or str(edge.get("subject_id")) != subject_id
            or str(edge.get("object_id")) != object_id
            or _safe_normalize(edge.get("predicate"))
            != _safe_normalize(match.get("predicate"))
        ):
            issues.add("visual_genome_scene_evidence_mismatch")


DEFAULT_SOURCE_VALIDATION_POLICIES = MappingProxyType(
    {
        "visual_genome": SourceValidationPolicy(
            allowed_knowledge_routes={
                0: (),
                1: (("P279",),),
                2: (("P279", "P279"),),
                3: (("P279", "P279", "P279"),),
            },
            max_scene_graph_hops=1,
            route_issue="visual_genome_route_invalid",
            scene_limit_issue="visual_genome_scene_graph_limit",
            evidence_validator=_validate_visual_genome_evidence,
            scene_validator=_validate_visual_genome_scene_evidence,
        ),
        "gldv2": SourceValidationPolicy(
            allowed_knowledge_routes={
                0: (),
                1: (("P131",),),
                2: (("P131", "P17"),),
                3: (("P131", "P131", "P17"),),
            },
            max_scene_graph_hops=0,
            route_issue="gldv2_route_invalid",
            scene_limit_issue="gldv2_scene_graph_forbidden",
            evidence_validator=_validate_gldv2_evidence,
        ),
    }
)


def _image_evidence_matches(refs: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    image = _mapping(refs.get("image"))
    if image is None or set(image) - {
        "image_id",
        "image_path",
        "image_url",
        "image_sha256",
        "source",
        "attribution",
        "image_attribution",
        "image_archive_uri",
    }:
        return False
    expected = {
        "image_id": row.get("image_id"),
        "image_path": row.get("image_path"),
        "image_url": row.get("image_url"),
        "image_sha256": row.get("image_sha256"),
        "source": row.get("source"),
    }
    if any(not _same(image.get(key), value) for key, value in expected.items()):
        return False
    if (
        "attribution" in image
        and "image_attribution" in image
        and not _same(image["attribution"], image["image_attribution"])
    ):
        return False
    attribution = image.get("image_attribution", image.get("attribution"))
    return _same(attribution, row.get("image_attribution"))


def _kg_evidence_matches(refs: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    kg = _mapping(refs.get("kg"))
    root = _mapping(row.get("root"))
    if kg is None or root is None:
        return False
    return (
        kg.get("entity_id") == root.get("qid")
        and _same(kg.get("property_route"), row.get("property_route"))
        and _same(kg.get("route"), row.get("route"))
        and _same(kg.get("path"), row.get("path"))
        and _same(refs.get("kg_property_route"), row.get("property_route"))
        and _same(refs.get("kg_route"), row.get("route"))
        and _same(refs.get("kg_path"), row.get("path"))
    )


def _required_evidence_matches(
    refs: Mapping[str, Any] | None,
    row: Mapping[str, Any],
) -> bool:
    if refs is None:
        return False
    if not _image_evidence_matches(refs, row) or not _kg_evidence_matches(refs, row):
        return False
    return all(
        key in refs and _same(refs.get(key), row.get(row_key))
        for key, row_key in (
            ("annotation", "annotation_evidence"),
            ("scene_graph_path", "scene_graph_path"),
            ("hop_components", "hop_components"),
        )
    )


def _validate_units(
    row: Mapping[str, Any], answer: str | None, issues: set[str]
) -> None:
    def validate_nested(item: Mapping[str, Any], depth: int = 0) -> None:
        if depth > 20:
            issues.add("unit_evidence_mismatch")
            return
        for nested_field in ("qa_units", "reasoning_units", "qae_triplets"):
            if nested_field not in item:
                continue
            nested_values = _sequence(item.get(nested_field))
            if nested_values is None or not all(
                isinstance(child, Mapping) for child in nested_values
            ):
                issues.add("unit_evidence_mismatch")
                continue
            for child in nested_values:
                if not _required_evidence_matches(
                    _mapping(child.get("evidence_refs")), row
                ):
                    issues.add("unit_evidence_mismatch")
                validate_nested(child, depth + 1)

    for field, issue in (
        ("qa_units", "qa_units_incomplete"),
        ("reasoning_units", "reasoning_units_incomplete"),
        ("qae_triplets", "qae_triplets_incomplete"),
    ):
        values = _sequence(row.get(field))
        if not values or not all(isinstance(item, Mapping) for item in values):
            issues.add(issue)
            continue
        for item in values:
            refs = _mapping(item.get("evidence_refs"))
            if not _required_evidence_matches(refs, row):
                issues.add(issue)
                issues.add("unit_evidence_mismatch")
            if field != "reasoning_units":
                if (
                    not _nonempty(item.get("question"))
                    or _safe_normalize(item.get("answer")) != answer
                ):
                    issues.add(issue)
            elif _safe_normalize(item.get("program_answer")) != answer:
                issues.add(issue)
            validate_nested(item)


def validate_row(
    row: Any,
    context: ValidationContext | None = None,
) -> tuple[str, ...]:
    """Return stable issue codes for arbitrary dirty input; never raise for a row."""
    issues: set[str] = set()
    try:
        if not isinstance(row, Mapping):
            return ("row_not_mapping",)
        source = row.get("source")
        source_policies = (
            context.source_policies
            if context is not None
            else DEFAULT_SOURCE_VALIDATION_POLICIES
        )
        source_policy = source_policies.get(source)
        image_id = row.get("image_id")
        if source_policy is None:
            issues.add("source_invalid")
        if not _nonempty(image_id):
            issues.add("image_id_missing")
        for field in ("image_path", "image_url", "image_sha256"):
            if not _nonempty(row.get(field)):
                issues.add(f"{field}_missing")
        if (
            type(row.get("image_sha256")) is str
            and _SHA256.fullmatch(row["image_sha256"].lower()) is None
        ):
            issues.add("image_sha256_invalid")
        if (
            type(row.get("image_width")) is not int
            or row.get("image_width", 0) <= 0
            or type(row.get("image_height")) is not int
            or row.get("image_height", 0) <= 0
        ):
            issues.add("image_dimensions_missing")
        attribution = _mapping(row.get("image_attribution"))
        if not attribution:
            issues.add("image_attribution_missing")
        root = _mapping(row.get("root"))
        link = _mapping(row.get("linking_evidence"))
        root_qid = root.get("qid") if root else row.get("entity_id")
        if not _nonempty(root_qid) or _QID.fullmatch(root_qid) is None:
            issues.add("root_qid_invalid")
        if link is None or link.get("wikidata_qid") != root_qid:
            issues.add("linking_evidence_mismatch")
        if (
            source == "visual_genome"
            and link is not None
            and link.get("source_value") in _UNSAFE_VG_SYNSETS
        ):
            issues.add("visual_genome_unsafe_synset")
        annotation = _mapping(row.get("annotation_evidence"))
        if source_policy is not None:
            source_policy.evidence_validator(annotation, link, attribution, issues)

        answers = _sequence(row.get("answers"))
        normalized_answers: list[str] = []
        if answers is None or len(answers) != 4:
            issues.add("answers_invalid")
        else:
            for value in answers:
                normalized = _safe_normalize(value)
                if normalized is None:
                    issues.add("answers_invalid")
                else:
                    normalized_answers.append(normalized)
            if len(normalized_answers) == 4 and len(set(normalized_answers)) != 4:
                issues.add("answers_normalized_duplicate")
        correct = _sequence(row.get("correct"))
        correct_index = None
        if (
            correct is None
            or len(correct) != 4
            or any(type(value) is not int or value not in (0, 1) for value in correct)
            or sum(correct) != 1
        ):
            issues.add("correct_invalid")
        else:
            correct_index = list(correct).index(1)
        program_answer = _safe_normalize(row.get("program_answer"))
        if (
            program_answer is None
            or correct_index is None
            or len(normalized_answers) != 4
            or normalized_answers[correct_index] != program_answer
            or program_answer
            in {
                value
                for index, value in enumerate(normalized_answers)
                if index != correct_index
            }
        ):
            issues.add("program_answer_mismatch")
        if source == "visual_genome" and program_answer is not None and (
            program_answer in _GENERIC_VG_TERMINALS
            or program_answer.startswith("type of ")
        ):
            issues.add("visual_genome_terminal_too_generic")

        hop = row.get("hop")
        components = _mapping(row.get("hop_components"))
        scene_path = _sequence(row.get("scene_graph_path"))
        property_route = _sequence(row.get("property_route"))
        kg_path = _sequence(row.get("path"))
        if type(hop) is not int or hop not in (1, 2, 3):
            issues.add("hop_invalid")
        component_values: dict[str, int] = {}
        if components is None or set(components) != {
            "scene_graph_hops",
            "knowledge_hops",
            "total_hops",
        }:
            issues.add("hop_components_invalid")
        else:
            for key in ("scene_graph_hops", "knowledge_hops", "total_hops"):
                value = components.get(key)
                if type(value) is not int or value < 0:
                    issues.add("hop_components_invalid")
                else:
                    component_values[key] = value
        if len(component_values) == 3:
            scene_hops = component_values["scene_graph_hops"]
            knowledge_hops = component_values["knowledge_hops"]
            total_hops = component_values["total_hops"]
            if (
                scene_hops + knowledge_hops != total_hops
                or total_hops != hop
                or scene_path is None
                or len(scene_path) != scene_hops
                or property_route is None
                or len(property_route) != knowledge_hops
                or kg_path is None
                or len(kg_path) != knowledge_hops
            ):
                issues.add("hop_components_mismatch")
            if type(row.get("has_scene_graph")) is not bool or row.get(
                "has_scene_graph"
            ) != (scene_hops > 0):
                issues.add("has_scene_graph_mismatch")
            if (
                source_policy is not None
                and scene_hops > source_policy.max_scene_graph_hops
            ):
                issues.add(source_policy.scene_limit_issue)
            if source_policy is not None and property_route is not None:
                allowed_routes = source_policy.allowed_knowledge_routes.get(
                    knowledge_hops, ()
                )
                if tuple(property_route) not in allowed_routes:
                    issues.add(source_policy.route_issue)
        if source_policy is not None and scene_path:
            if source_policy.max_scene_graph_hops == 0:
                issues.add(source_policy.scene_limit_issue)
            if source_policy.scene_validator is not None:
                source_policy.scene_validator(annotation, scene_path, issues)

        if property_route is None or kg_path is None:
            issues.add("kg_path_invalid")
        else:
            current_qid = root_qid
            for index, triple in enumerate(kg_path):
                triple_map = _mapping(triple)
                triple_root = _mapping(triple_map.get("root")) if triple_map else None
                prop = _mapping(triple_map.get("property")) if triple_map else None
                tail = _mapping(triple_map.get("tail")) if triple_map else None
                if not (triple_root and prop and tail):
                    issues.add("kg_triple_incomplete")
                    continue
                if triple_root.get("qid") != current_qid:
                    issues.add("kg_path_not_contiguous")
                property_id = prop.get("id")
                if (
                    not _nonempty(property_id)
                    or _PID.fullmatch(property_id) is None
                    or index >= len(property_route)
                    or property_route[index] != property_id
                    or not _nonempty(prop.get("label"))
                    or not _nonempty(prop.get("answer_type"))
                ):
                    issues.add("kg_triple_incomplete")
                if (
                    not _nonempty(tail.get("label"))
                    or not _nonempty(tail.get("type"))
                    or triple_map.get("rank") not in {"normal", "preferred"}
                ):
                    issues.add("kg_triple_incomplete")
                if (
                    _safe_normalize(triple_root.get("label")) is not None
                    and _safe_normalize(triple_root.get("label"))
                    == _safe_normalize(tail.get("label"))
                ):
                    issues.add("kg_same_label_edge")
                if index < len(kg_path) - 1:
                    if (
                        not _nonempty(tail.get("qid"))
                        or _QID.fullmatch(tail["qid"]) is None
                    ):
                        issues.add("kg_path_not_contiguous")
                    current_qid = tail.get("qid")
            if kg_path and program_answer is not None:
                tail = _mapping(_mapping(kg_path[-1]).get("tail"))
                if tail is None or _safe_normalize(tail.get("label")) != program_answer:
                    issues.add("terminal_answer_mismatch")

        question = row.get("question")
        if not _nonempty(question):
            issues.add("question_missing")
        elif _PLACEHOLDER.search(question):
            issues.add("question_template_placeholder")
        elif program_answer is not None:
            normalized_question = _safe_normalize(question)
            if normalized_question is not None and (
                f" {program_answer} " in f" {normalized_question} "
            ):
                issues.add("answer_leaked_in_question")
        if row.get("route_verified") is not True:
            issues.add("route_not_verified")
        refs = _mapping(row.get("evidence_refs"))
        if refs is None:
            issues.add("evidence_refs_incomplete")
        else:
            expected = {
                "annotation": annotation,
                "scene_graph_path": list(scene_path)
                if scene_path is not None
                else None,
                "hop_components": components,
                "kg_property_route": list(property_route)
                if property_route is not None
                else None,
                "kg_path": list(kg_path) if kg_path is not None else None,
            }
            if any(
                key not in refs or not _same(refs.get(key), value)
                for key, value in expected.items()
            ):
                issues.add("evidence_refs_incomplete")
            image_ref = _mapping(refs.get("image"))
            if (
                image_ref is None
                or image_ref.get("image_id") != image_id
                or image_ref.get("source") != source
            ):
                issues.add("evidence_refs_incomplete")
            if not _image_evidence_matches(refs, row):
                issues.add("image_evidence_mismatch")
            if not _kg_evidence_matches(refs, row):
                issues.add("kg_evidence_mismatch")
        _validate_units(row, program_answer, issues)

        if context is not None and source_policy is not None and _nonempty(image_id):
            manifest = context.get(source, image_id)
            if manifest is not None:
                comparisons = (
                    ("image_path", "image_path", "manifest_path_mismatch"),
                    ("image_url", "image_url", "manifest_url_mismatch"),
                    ("image_sha256", "image_sha256", "manifest_sha256_mismatch"),
                    ("image_width", "image_width", "manifest_dimensions_mismatch"),
                    ("image_height", "image_height", "manifest_dimensions_mismatch"),
                    (
                        "image_attribution",
                        "image_attribution",
                        "manifest_attribution_mismatch",
                    ),
                )
                for row_key, manifest_key, issue in comparisons:
                    if manifest.get(manifest_key) is not None and not _same(
                        row.get(row_key), manifest.get(manifest_key)
                    ):
                        issues.add(issue)
                for field, issue in (
                    ("annotation_evidence", "manifest_annotation_mismatch"),
                    ("linking_evidence", "manifest_link_mismatch"),
                ):
                    if manifest.get(field) is not None and not _same(
                        row.get(field), manifest.get(field)
                    ):
                        issues.add(issue)
            issues.update(context.verify_image(source, image_id, row))
    except Exception:
        issues.add("row_validation_internal_error")
    return tuple(sorted(issues))


def row_identity(
    row: Mapping[str, Any],
) -> tuple[str, str, tuple[str, ...], tuple[str, ...], str]:
    source = str(row.get("source") or "")
    image_id = str(row.get("image_id") or "")
    scene = _sequence(row.get("scene_graph_path")) or ()
    edge_ids = tuple(
        str(edge.get("relationship_id") or edge.get("id") or "")
        for edge in scene
        if isinstance(edge, Mapping)
    )
    route = tuple(str(value) for value in (_sequence(row.get("property_route")) or ()))
    return (
        source,
        image_id,
        edge_ids,
        route,
        _safe_normalize(row.get("program_answer")) or "",
    )


def _quality_key(row: Mapping[str, Any], seed: int) -> tuple[Any, ...]:
    refs = _mapping(row.get("evidence_refs")) or {}
    evidence_score = sum(
        refs.get(key) is not None
        for key in ("image", "kg", "annotation", "hop_components")
    )
    hard_negatives = (_mapping(row.get("quality_scores")) or {}).get(
        "hard_negative_count", 0
    )
    question = str(row.get("question") or "")
    digest = hashlib.sha256(f"{seed}:{row_identity(row)!r}".encode()).hexdigest()
    return (
        -int(row.get("route_verified") is True),
        -evidence_score,
        -int(type(hard_negatives) is int and hard_negatives >= 3),
        -len(question.split()),
        digest,
        row_identity(row),
    )


def _failure(source: str, name: str) -> AcceptanceError:
    return AcceptanceError(f"{source}:{name}")


def select_quality_rows(
    rows: Iterable[Mapping[str, Any]],
    contract: AcceptanceContract | None = None,
    *,
    context: ValidationContext | None = None,
    seed: int = 20260713,
) -> list[dict[str, Any]]:
    contract = contract or AcceptanceContract()
    if not isinstance(contract, AcceptanceContract) or type(seed) is not int:
        raise TypeError("contract and seed are invalid.")
    ranked_all = sorted(
        (row for row in rows if not validate_row(row, context)),
        key=lambda row: _quality_key(row, seed),
    )
    seen_identities: set[tuple[Any, ...]] = set()
    ranked: list[Mapping[str, Any]] = []
    for row in ranked_all:
        identity = row_identity(row)
        if identity not in seen_identities:
            ranked.append(row)
            seen_identities.add(identity)
    by_source: dict[str, list[Mapping[str, Any]]] = {
        source: [] for source in contract.source_ids
    }
    by_source_hop: dict[tuple[str, int], list[Mapping[str, Any]]] = {
        (source, hop): [] for source in contract.source_ids for hop in (1, 2, 3)
    }
    by_image: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in ranked:
        source = str(row["source"])
        image = (source, str(row["image_id"]))
        by_source[source].append(row)
        by_source_hop[(source, row["hop"])].append(row)
        by_image.setdefault(image, []).append(row)
    selected: list[Mapping[str, Any]] = []
    selected_ids: set[tuple[Any, ...]] = set()
    per_image: Counter[tuple[str, str]] = Counter()
    per_source: Counter[str] = Counter()
    per_source_hop: Counter[tuple[str, int]] = Counter()
    per_image_answers: set[tuple[str, str, str]] = set()

    def add(row: Mapping[str, Any]) -> bool:
        identity = row_identity(row)
        image = (str(row["source"]), str(row["image_id"]))
        image_answer = (*image, _safe_normalize(row.get("program_answer")) or "")
        if (
            identity in selected_ids
            or image_answer in per_image_answers
            or per_image[image] >= contract.max_qa_per_image
        ):
            return False
        selected.append(row)
        selected_ids.add(identity)
        per_image_answers.add(image_answer)
        per_image[image] += 1
        per_source[image[0]] += 1
        per_source_hop[(image[0], row["hop"])] += 1
        return True

    for source in contract.source_ids:
        for hop in (1, 2, 3):
            for row in by_source_hop[(source, hop)]:
                if per_source_hop[(source, hop)] >= contract.min_hop_counts[hop]:
                    break
                add(row)
            count = per_source_hop[(source, hop)]
            if count < contract.min_hop_counts[hop]:
                raise _failure(
                    source, f"hop_{hop}_below_{contract.min_hop_counts[hop]}"
                )
    required_images = (
        set(context._index)
        if context is not None
        else {(str(row["source"]), str(row["image_id"])) for row in ranked}
    )
    for source, image_id in sorted(required_images):
        if per_image[(source, image_id)] == 0:
            candidate = next(
                (
                    row
                    for row in by_image.get((source, image_id), ())
                    if row_identity(row) not in selected_ids
                ),
                None,
            )
            if candidate is None or not add(candidate):
                raise _failure(source, f"image_without_qa:{image_id}")
    for source in contract.source_ids:
        for row in by_source[source]:
            if per_source[source] >= contract.min_qa_per_source:
                break
            add(row)
        count = per_source[source]
        if count < contract.min_qa_per_source:
            raise _failure(source, f"qa_below_{contract.min_qa_per_source}")
    return [
        _plain_copy(row)
        for row in sorted(
            selected,
            key=lambda row: (
                row["source"],
                str(row["image_id"]),
                row["hop"],
                _quality_key(row, seed),
            ),
        )
    ]


def select_review_rows(
    rows: Iterable[Mapping[str, Any]],
    contract: AcceptanceContract | None = None,
    *,
    seed: int = 20260713,
) -> list[dict[str, Any]]:
    contract = contract or AcceptanceContract()
    rows = tuple(rows)
    selected: list[Mapping[str, Any]] = []
    for source in contract.source_ids:
        for hop in (1, 2, 3):
            candidates = sorted(
                (
                    row
                    for row in rows
                    if row.get("source") == source and row.get("hop") == hop
                ),
                key=lambda row: (
                    hashlib.sha256(
                        f"review:{seed}:{row_identity(row)!r}".encode()
                    ).hexdigest(),
                    row_identity(row),
                ),
            )
            chosen: list[Mapping[str, Any]] = []
            seen_images: set[str] = set()
            seen_routes: set[tuple[str, ...]] = set()
            seen_answers: set[str] = set()
            for pass_number in (0, 1):
                for row in candidates:
                    if row in chosen:
                        continue
                    route = tuple(
                        str(item)
                        for item in (_sequence(row.get("property_route")) or ())
                    )
                    answer = _safe_normalize(row.get("program_answer")) or ""
                    image = str(row.get("image_id"))
                    adds_coverage = (
                        image not in seen_images
                        or route not in seen_routes
                        or answer not in seen_answers
                    )
                    if pass_number == 0 and not adds_coverage:
                        continue
                    chosen.append(row)
                    seen_images.add(image)
                    seen_routes.add(route)
                    seen_answers.add(answer)
                    if len(chosen) == contract.min_review_per_source_hop:
                        break
                if len(chosen) == contract.min_review_per_source_hop:
                    break
            if len(chosen) < contract.min_review_per_source_hop:
                raise _failure(
                    source,
                    f"review_hop_{hop}_below_{contract.min_review_per_source_hop}",
                )
            selected.extend(chosen)
    return [_plain_copy(row) for row in selected]


def _rejection_histogram(rejected_rows: Iterable[Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rejected in rejected_rows:
        if isinstance(rejected, Mapping):
            issues = _sequence(rejected.get("issues")) or ()
        else:
            issues = _sequence(rejected) or ()
        counts.update(str(issue) for issue in issues)
    return dict(sorted(counts.items()))


def build_acceptance_report(
    rows: Iterable[Mapping[str, Any]],
    manifests: Iterable[Mapping[str, Any]] | Mapping[str, Iterable[Mapping[str, Any]]],
    contract: AcceptanceContract | None = None,
    *,
    context: ValidationContext | None = None,
    rejected_rows: Iterable[Any] = (),
    seed: int = 20260713,
) -> dict[str, Any]:
    contract = contract or AcceptanceContract()
    context = context or ValidationContext(manifests)
    rows = tuple(rows)
    rejected_rows = tuple(rejected_rows)
    rejection_histogram = _rejection_histogram(rejected_rows)
    failures: set[str] = set(context.manifest_issues)
    failures.update(
        issue for issue in rejection_histogram if issue != "not_selected"
    )
    issue_counts: Counter[str] = Counter()
    identities: Counter[tuple[Any, ...]] = Counter()
    source_counts: dict[str, dict[str, Any]] = {}
    for row in rows:
        issues = validate_row(row, context)
        issue_counts.update(issues)
        if not issues:
            identities[row_identity(row)] += 1
    if issue_counts:
        failures.add("row_validation_failed")
    for source in contract.source_ids:
        source_manifests = [
            item for item in context.manifests if item.get("source") == source
        ]
        source_rows = [row for row in rows if row.get("source") == source]
        images = {str(item.get("image_id")) for item in source_manifests}
        hop_counts = Counter(row.get("hop") for row in source_rows)
        per_image = Counter(str(row.get("image_id")) for row in source_rows)
        image_answers = Counter(
            (
                str(row.get("image_id")),
                _safe_normalize(row.get("program_answer")) or "",
            )
            for row in source_rows
        )
        if len(images) != contract.images_per_source:
            failures.add(f"{source}:images_not_exact_{contract.images_per_source}")
        if len(source_rows) < contract.min_qa_per_source:
            failures.add(f"{source}:qa_below_{contract.min_qa_per_source}")
        for hop in (1, 2, 3):
            if hop_counts[hop] < contract.min_hop_counts[hop]:
                failures.add(f"{source}:hop_{hop}_below_{contract.min_hop_counts[hop]}")
        if any(per_image[image] == 0 for image in images):
            failures.add(f"{source}:image_without_qa")
        if any(count > contract.max_qa_per_image for count in per_image.values()):
            failures.add(f"{source}:image_above_{contract.max_qa_per_image}_qa")
        if any(count > 1 for count in image_answers.values()):
            failures.add(f"{source}:duplicate_answer_per_image")
        if any(
            count > 1 and identity[0] == source
            for identity, count in identities.items()
        ):
            failures.add(f"{source}:duplicate_identity")
        source_counts[source] = {
            "image_count": len(images),
            "qa_count": len(source_rows),
            "hop_counts": {str(hop): hop_counts[hop] for hop in (1, 2, 3)},
            "qa_per_image": dict(sorted(Counter(per_image.values()).items())),
            "unique_routes": len(
                {tuple(row.get("property_route") or ()) for row in source_rows}
            ),
            "unique_answers": len(
                {_safe_normalize(row.get("program_answer")) for row in source_rows}
            ),
        }
    if len(rows) <= sum(item["image_count"] for item in source_counts.values()):
        failures.add("total_qa_not_above_total_images")
    review_rows: list[dict[str, Any]] = []
    try:
        review_rows = select_review_rows(rows, contract, seed=seed)
    except AcceptanceError as exc:
        failures.add(str(exc))
    report = {
        "schema_version": "reasoningvqa-acceptance-report-v1",
        "validator_version": VALIDATOR_VERSION,
        "config": {
            "source_ids": list(contract.source_ids),
            "images_per_source": contract.images_per_source,
            "min_qa_per_source": contract.min_qa_per_source,
            "min_hop_counts": {
                str(key): value for key, value in contract.min_hop_counts.items()
            },
            "max_qa_per_image": contract.max_qa_per_image,
            "min_review_per_source_hop": contract.min_review_per_source_hop,
            "test_mode": contract.test_mode,
            "seed": seed,
        },
        "accepted": not failures,
        "failures": sorted(failures),
        "rejection_histogram": rejection_histogram,
        "validation_issue_histogram": dict(sorted(issue_counts.items())),
        "source_counts": source_counts,
        "total_image_count": sum(
            item["image_count"] for item in source_counts.values()
        ),
        "total_qa_count": len(rows),
        "input_row_count": len(rows) + len(rejected_rows),
        "selected_row_count": len(rows),
        "rejected_row_count": len(rejected_rows),
        "selected_identities": [
            _plain_copy(identity)
            for identity in sorted(row_identity(row) for row in rows)
        ],
        "rejected_identities": sorted(
            (
                _plain_copy(rejected.get("identity"))
                for rejected in rejected_rows
                if isinstance(rejected, Mapping)
                and rejected.get("identity") is not None
            ),
            key=repr,
        ),
        "unique_identity_count": len(identities),
        "decode_checksum": {
            "checked_images": len(context._image_cache),
            "failed_images": sum(
                bool(cache_entry[2]) for cache_entry in context._image_cache.values()
            ),
        },
        "review_sample_count": len(review_rows),
        "review_rows": review_rows,
        "review_ids": [str(row.get("question_id")) for row in review_rows],
    }
    return _plain_copy(report)


__all__ = [
    "AcceptanceContract",
    "AcceptanceError",
    "DEFAULT_SOURCE_VALIDATION_POLICIES",
    "SOURCE_IDS",
    "SourceValidationPolicy",
    "VALIDATOR_VERSION",
    "ValidationContext",
    "build_acceptance_report",
    "normalized_choice",
    "row_identity",
    "select_quality_rows",
    "select_review_rows",
    "validate_row",
]

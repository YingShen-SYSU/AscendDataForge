from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
import csv
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Protocol, TextIO
from urllib.parse import unquote, urlparse

from .knowledge_reasoning_vqa_sources import (
    CanonicalVisualRoot,
    EntityLinkEvidence,
)
from .knowledge_reasoning_vqa_wikidata import normalize_commons_category


_IMAGE_ID = re.compile(r"[0-9a-f]{16}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COUNTER_KEYS = (
    "duplicate_category",
    "duplicate_train",
    "duplicate_attribution",
    "missing_category",
    "missing_train",
    "missing_attribution",
    "incomplete_attribution",
    "empty_landmark",
)


class Gldv2AnnotationError(ValueError):
    """Raised when GLDv2 metadata cannot be joined without ambiguity."""


class RecoverableImageFetchError(RuntimeError):
    """A transport, decode, hash, or image-schema failure eligible for fallback."""


class ImageMetadataProvider(Protocol):
    def resolve(
        self,
        image_id: str,
        original_url: str,
        category: str,
    ) -> Mapping[str, Any]:
        """Resolve one retained GLDv2 image without adapter-owned I/O."""


def _freeze(value: Any, path: str) -> Any:
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise Gldv2AnnotationError(f"{path} mapping keys must be strings.")
            frozen[key] = _freeze(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}[{index}]") for index, item in enumerate(value))
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise Gldv2AnnotationError(
        f"{path} contains unsupported value type {type(value).__name__}."
    )


def _nonempty(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Gldv2AnnotationError(f"{field_name} must be a nonempty string.")
    return value.strip()


def _landmark_id(value: Any, field_name: str = "landmark_id") -> str:
    raw = _nonempty(value, field_name)
    if not raw.isascii() or not raw.isdecimal():
        raise Gldv2AnnotationError(
            f"{field_name} must be a nonnegative decimal string."
        )
    return raw.lstrip("0") or "0"


def _image_id(value: Any, field_name: str = "image_id") -> str:
    raw = _nonempty(value, field_name)
    if _IMAGE_ID.fullmatch(raw) is None:
        raise Gldv2AnnotationError(
            f"{field_name} must be exactly 16 lowercase hexadecimal characters."
        )
    return raw


def _positive_int(value: Any, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise Gldv2AnnotationError(f"{field_name} must be a positive exact integer.")
    return value


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Gldv2AnnotationError(f"{field_name} must be a mapping.")
    if any(type(key) is not str for key in value):
        raise Gldv2AnnotationError(f"{field_name} mapping keys must be strings.")
    return value


def _strict_sequence(value: Any, field_name: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise Gldv2AnnotationError(f"{field_name} must be a non-string sequence.")
    return value


def _absolute_url(value: Any, field_name: str, *, https: bool = False) -> str:
    url = _nonempty(value, field_name)
    if any(ord(character) < 32 or ord(character) == 127 for character in url):
        raise Gldv2AnnotationError(f"{field_name} URL cannot contain control characters.")
    parsed = urlparse(url)
    schemes = {"https"} if https else {"http", "https"}
    try:
        port = parsed.port
    except ValueError as exc:
        raise Gldv2AnnotationError(f"{field_name} URL has an invalid port.") from exc
    if (
        parsed.scheme not in schemes
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or parsed.query
        or parsed.fragment
        or not parsed.path
        or any(
            ord(character) < 32 or ord(character) == 127
            for character in unquote(parsed.path)
        )
    ):
        qualifier = "https " if https else "http or https "
        raise Gldv2AnnotationError(
            f"{field_name} must be a canonical absolute {qualifier}URL without "
            "credentials, port, query, fragment, or control characters."
        )
    return url


def _upload_commons_url(
    value: Any,
    field_name: str,
    *,
    require_https: bool = False,
) -> str:
    url = _absolute_url(value, field_name, https=require_https)
    parsed = urlparse(url)
    if (
        (parsed.hostname or "").lower() != "upload.wikimedia.org"
        or not parsed.path.startswith("/wikipedia/commons/")
        or parsed.path == "/wikipedia/commons/"
    ):
        raise Gldv2AnnotationError(
            f"{field_name} must use upload.wikimedia.org/wikipedia/commons/."
        )
    return url


def _commons_file_url(value: Any, field_name: str) -> str:
    url = _absolute_url(value, field_name)
    parsed = urlparse(url)
    if (
        (parsed.hostname or "").lower() != "commons.wikimedia.org"
        or not parsed.path.startswith("/wiki/File:")
        or parsed.path == "/wiki/File:"
    ):
        raise Gldv2AnnotationError(
            f"{field_name} must use commons.wikimedia.org/wiki/File:."
        )
    return url


def _commons_category_url(value: Any, field_name: str) -> str:
    url = _absolute_url(value, field_name)
    parsed = urlparse(url)
    if (
        (parsed.hostname or "").lower() != "commons.wikimedia.org"
        or not parsed.path.startswith("/wiki/Category:")
        or parsed.path == "/wiki/Category:"
    ):
        raise Gldv2AnnotationError(
            f"{field_name} must use commons.wikimedia.org/wiki/Category:."
        )
    return url


def _canonical_https(url: str) -> str:
    parsed = urlparse(url)
    return parsed._replace(scheme="https").geturl()


@dataclass(frozen=True)
class CleanLandmarkCandidate:
    landmark_id: str
    image_ids: tuple[str, ...]
    clean_row: Mapping[str, Any]
    category_url: str | None = None
    category_title: str | None = None
    category_row: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        landmark_id = _landmark_id(self.landmark_id)
        image_ids = tuple(_image_id(value) for value in _strict_sequence(self.image_ids, "image_ids"))
        if not image_ids:
            raise Gldv2AnnotationError("image_ids must be nonempty.")
        if len(set(image_ids)) != len(image_ids):
            raise Gldv2AnnotationError("image_ids must not contain duplicates.")
        clean_row = _mapping(self.clean_row, "clean_row")
        if _landmark_id(clean_row.get("landmark_id"), "clean_row.landmark_id") != landmark_id:
            raise Gldv2AnnotationError("clean_row.landmark_id must match landmark_id.")
        raw_images = {
            _image_id(value, "clean_row.images")
            for value in _nonempty(clean_row.get("images"), "clean_row.images").split()
        }
        if not set(image_ids).issubset(raw_images):
            raise Gldv2AnnotationError("image_ids must come from clean_row.images.")
        category_url = self.category_url
        category_title = self.category_title
        category_row = self.category_row
        if len({category_url is None, category_title is None, category_row is None}) != 1:
            raise Gldv2AnnotationError(
                "category URL, title, and raw row must all be set or all be absent."
            )
        if category_url is not None:
            category_url = _commons_category_url(category_url, "category_url")
            try:
                normalized = normalize_commons_category(category_url)
            except ValueError as exc:
                raise Gldv2AnnotationError(str(exc)) from exc
            category_title = _nonempty(category_title, "category_title")
            if category_title != normalized:
                raise Gldv2AnnotationError(
                    "category_title must equal the normalized Commons category title."
                )
            category_row = _mapping(category_row, "category_row")
            if _landmark_id(category_row.get("landmark_id"), "category_row.landmark_id") != landmark_id:
                raise Gldv2AnnotationError("category_row.landmark_id must match landmark_id.")
            if category_row.get("category") != category_url:
                raise Gldv2AnnotationError("category_row.category must match category_url.")
        object.__setattr__(self, "landmark_id", landmark_id)
        object.__setattr__(self, "image_ids", image_ids)
        object.__setattr__(self, "clean_row", _freeze(clean_row, "clean_row"))
        object.__setattr__(self, "category_url", category_url)
        object.__setattr__(self, "category_title", category_title)
        object.__setattr__(
            self,
            "category_row",
            None if category_row is None else _freeze(category_row, "category_row"),
        )


@dataclass(frozen=True)
class Gldv2ImageRecord:
    image_id: str
    landmark_id: str
    original_url: str
    attribution: Mapping[str, Any]
    train_row: Mapping[str, Any]
    attribution_row: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "image_id", _image_id(self.image_id))
        object.__setattr__(self, "landmark_id", _landmark_id(self.landmark_id))
        object.__setattr__(
            self,
            "original_url",
            _absolute_url(self.original_url, "original_url"),
        )
        for name in ("attribution", "train_row", "attribution_row"):
            object.__setattr__(self, name, _freeze(_mapping(getattr(self, name), name), name))
        if self.train_row.get("id") != self.image_id:
            raise Gldv2AnnotationError("train_row.id must match image_id.")
        if _landmark_id(self.train_row.get("landmark_id"), "train_row.landmark_id") != self.landmark_id:
            raise Gldv2AnnotationError("train_row.landmark_id must match landmark_id.")
        if self.train_row.get("url") != self.original_url:
            raise Gldv2AnnotationError("train_row.url must match original_url.")
        if self.attribution_row.get("id") != self.image_id:
            raise Gldv2AnnotationError("attribution_row.id must match image_id.")
        if self.attribution_row.get("url") != self.attribution.get("source_url"):
            raise Gldv2AnnotationError("attribution_row.url must match attribution source_url.")
        for field_name in ("author", "license", "title"):
            if self.attribution_row.get(field_name) != self.attribution.get(field_name):
                raise Gldv2AnnotationError(
                    f"attribution_row.{field_name} must match derived attribution."
                )


@dataclass(frozen=True)
class JoinedLandmarkCandidate:
    clean: CleanLandmarkCandidate
    images: tuple[Gldv2ImageRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.clean, CleanLandmarkCandidate):
            raise Gldv2AnnotationError("clean must be a CleanLandmarkCandidate.")
        images = tuple(_strict_sequence(self.images, "images"))
        if not images or not all(isinstance(image, Gldv2ImageRecord) for image in images):
            raise Gldv2AnnotationError("images must contain Gldv2ImageRecord values.")
        if any(image.landmark_id != self.clean.landmark_id for image in images):
            raise Gldv2AnnotationError("joined image landmark_id must match clean landmark_id.")
        if tuple(image.image_id for image in images) != tuple(
            image_id for image_id in self.clean.image_ids if image_id in {image.image_id for image in images}
        ):
            raise Gldv2AnnotationError("joined images must preserve clean fallback order.")
        object.__setattr__(self, "images", images)


@dataclass(frozen=True)
class Gldv2JoinResult:
    candidates: tuple[JoinedLandmarkCandidate, ...]
    rejection_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        candidates = tuple(_strict_sequence(self.candidates, "candidates"))
        if not all(isinstance(item, JoinedLandmarkCandidate) for item in candidates):
            raise Gldv2AnnotationError("candidates must contain joined landmark values.")
        counts = dict(_mapping(self.rejection_counts, "rejection_counts"))
        if any(type(key) is not str or type(value) is not int or value < 0 for key, value in counts.items()):
            raise Gldv2AnnotationError(
                "rejection_counts must map strings to nonnegative exact integers."
            )
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "rejection_counts", MappingProxyType(counts))


@dataclass(frozen=True)
class VerifiedLocalImage:
    image_id: str
    path: str
    sha256: str
    width: int
    height: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "image_id", _image_id(self.image_id))
        object.__setattr__(self, "path", _nonempty(self.path, "path"))
        sha256 = _nonempty(self.sha256, "sha256")
        if _SHA256.fullmatch(sha256) is None:
            raise Gldv2AnnotationError("sha256 must be 64 lowercase hexadecimal characters.")
        object.__setattr__(self, "sha256", sha256)
        object.__setattr__(self, "width", _positive_int(self.width, "width"))
        object.__setattr__(self, "height", _positive_int(self.height, "height"))


@dataclass(frozen=True)
class ResolvedImageMetadata:
    image_id: str
    original_url: str
    category_url: str
    resolved_url: str
    source_url: str
    raw_metadata: Mapping[str, Any]
    author: str = field(init=False)
    license: str = field(init=False)
    title: str = field(init=False)

    def __post_init__(self) -> None:
        image_id = _image_id(self.image_id)
        original_url = _upload_commons_url(self.original_url, "original_url")
        category_url = _commons_category_url(self.category_url, "category_url")
        try:
            normalize_commons_category(category_url)
        except ValueError as exc:
            raise Gldv2AnnotationError(str(exc)) from exc
        resolved_url = _upload_commons_url(
            self.resolved_url,
            "resolved_url",
            require_https=True,
        )
        source_url = _commons_file_url(self.source_url, "source_url")
        raw_metadata = _mapping(self.raw_metadata, "raw_metadata")
        raw_resolved_url = _upload_commons_url(
            raw_metadata.get("resolved_url"),
            "raw_metadata.resolved_url",
        )
        if _canonical_https(raw_resolved_url) != resolved_url:
            raise Gldv2AnnotationError(
                "raw_metadata.resolved_url must match resolved_url."
            )
        if raw_metadata.get("source_url") != self.source_url:
            raise Gldv2AnnotationError(
                "raw_metadata.source_url must match source_url."
            )
        author_fields = [
            key for key in ("author", "artist", "creator") if key in raw_metadata
        ]
        if len(author_fields) != 1:
            raise Gldv2AnnotationError(
                "resolved metadata requires exactly one author, artist, or creator field."
            )
        author = _nonempty(
            raw_metadata[author_fields[0]],
            f"raw_metadata.{author_fields[0]}",
        )
        license_name = _nonempty(raw_metadata.get("license"), "raw_metadata.license")
        title = _nonempty(raw_metadata.get("title"), "raw_metadata.title")
        object.__setattr__(self, "image_id", image_id)
        object.__setattr__(self, "original_url", original_url)
        object.__setattr__(self, "category_url", category_url)
        object.__setattr__(self, "resolved_url", resolved_url)
        object.__setattr__(self, "source_url", source_url)
        object.__setattr__(self, "author", author)
        object.__setattr__(self, "license", license_name)
        object.__setattr__(self, "title", title)
        object.__setattr__(
            self,
            "raw_metadata",
            _freeze(raw_metadata, "raw_metadata"),
        )


@dataclass(frozen=True)
class FetchFailure:
    image_id: str
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "image_id", _image_id(self.image_id))
        object.__setattr__(self, "reason", _nonempty(self.reason, "reason"))


@dataclass(frozen=True)
class FetchResult:
    selected: VerifiedLocalImage
    failures: tuple[FetchFailure, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.selected, VerifiedLocalImage):
            raise Gldv2AnnotationError("selected must be a VerifiedLocalImage.")
        failures = tuple(_strict_sequence(self.failures, "failures"))
        if not all(isinstance(failure, FetchFailure) for failure in failures):
            raise Gldv2AnnotationError("failures must contain FetchFailure values.")
        object.__setattr__(self, "failures", failures)


def rank_clean_landmarks(
    rows: Iterable[Mapping[str, Any]],
    seed: int,
    fallback_count: int,
    eligible_image_ids: frozenset[str] | None = None,
) -> tuple[CleanLandmarkCandidate, ...]:
    seed = _positive_int(seed, "seed")
    fallback_count = _positive_int(fallback_count, "fallback_count")
    if eligible_image_ids is not None:
        if not isinstance(eligible_image_ids, frozenset):
            raise Gldv2AnnotationError("eligible_image_ids must be a frozenset.")
        eligible_image_ids = frozenset(
            _image_id(image_id, "eligible_image_ids")
            for image_id in eligible_image_ids
        )
    by_landmark: dict[
        str, tuple[frozenset[str], frozenset[str], Mapping[str, Any]]
    ] = {}
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"rows[{index}]")
        landmark_id = _landmark_id(row.get("landmark_id"), f"rows[{index}].landmark_id")
        images = _nonempty(row.get("images"), f"rows[{index}].images").split()
        official_image_ids = frozenset(
            _image_id(image_id, f"rows[{index}].image_id") for image_id in images
        )
        image_ids = official_image_ids
        if eligible_image_ids is not None:
            image_ids &= eligible_image_ids
            if not image_ids:
                continue
        if not image_ids:
            raise Gldv2AnnotationError(f"rows[{index}] has no image_id values.")
        frozen_row = _freeze(row, f"rows[{index}]")
        previous = by_landmark.get(landmark_id)
        if previous is not None and previous[0] != official_image_ids:
            raise Gldv2AnnotationError(
                f"conflicting clean rows for landmark_id {landmark_id}."
            )
        if previous is None or tuple(sorted(row.items())) < tuple(
            sorted(previous[2].items())
        ):
            by_landmark[landmark_id] = (
                official_image_ids,
                image_ids,
                frozen_row,
            )

    ranked: list[CleanLandmarkCandidate] = []
    for landmark_id in sorted(by_landmark, key=lambda value: int(value)):
        image_ids = sorted(
            by_landmark[landmark_id][1],
            key=lambda image_id: hashlib.sha256(
                f"{seed}:{landmark_id}:{image_id}".encode("utf-8")
            ).hexdigest(),
        )[:fallback_count]
        ranked.append(
            CleanLandmarkCandidate(
                landmark_id,
                tuple(image_ids),
                by_landmark[landmark_id][2],
            )
        )
    return tuple(ranked)


def _csv_rows(
    path_or_stream: str | Path | TextIO,
    schema_name: str,
    fields: Mapping[str, tuple[str, ...]],
) -> Iterable[tuple[dict[str, str], dict[str, str]]]:
    if isinstance(path_or_stream, (str, Path)):
        context = open(path_or_stream, "r", encoding="utf-8", newline="")
    elif hasattr(path_or_stream, "read"):
        context = nullcontext(path_or_stream)
    else:
        raise Gldv2AnnotationError(f"{schema_name} must be a path or text stream.")
    with context as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers or any(not isinstance(header, str) for header in headers):
            raise Gldv2AnnotationError(f"{schema_name} schema requires a header row.")
        expected_headers = tuple(aliases[0] for aliases in fields.values())
        if any(len(aliases) != 1 for aliases in fields.values()) or tuple(headers) != expected_headers:
            raise Gldv2AnnotationError(
                f"{schema_name} schema must exactly equal {expected_headers}."
            )
        selected: dict[str, str] = {}
        for canonical, aliases in fields.items():
            matches = [alias for alias in aliases if alias in headers]
            if len(matches) != 1:
                raise Gldv2AnnotationError(
                    f"{schema_name} schema requires exactly one of {aliases} for {canonical}."
                )
            selected[canonical] = matches[0]
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise Gldv2AnnotationError(
                    f"{schema_name} row {row_number} has more columns than its schema."
                )
            raw = {key: value for key, value in row.items() if key is not None}
            yield ({key: raw[column] for key, column in selected.items()}, raw)


def _canonical_raw_row(
    raw: Mapping[str, str],
    replacements: Mapping[tuple[str, ...], str],
) -> Mapping[str, Any]:
    canonical = dict(raw)
    for aliases, value in replacements.items():
        for alias in aliases:
            if alias in canonical:
                canonical[alias] = value
    return _freeze(canonical, "csv_row")


def _attribution_from_rows(
    original_url: str,
    selected: Mapping[str, str],
    raw: Mapping[str, str],
) -> Mapping[str, Any] | None:
    author = selected["author"].strip()
    license_name = selected["license"].strip()
    source_url = selected["source_url"].strip()
    title = selected["title"].strip()
    if not author or not license_name or not source_url or not title:
        return None
    result: dict[str, Any] = {
        "original_url": original_url,
        "source_url": _commons_file_url(source_url, "attribution.url"),
        "author": author,
        "license": license_name,
        "title": title,
    }
    return result


def join_gldv2_metadata(
    clean_rows: str | Path | TextIO,
    category_rows: str | Path | TextIO,
    train_rows: str | Path | TextIO,
    attribution_rows: str | Path | TextIO,
    *,
    seed: int,
    fallback_count: int,
    eligible_image_ids: frozenset[str] | None = None,
) -> Gldv2JoinResult:
    clean = rank_clean_landmarks(
        (raw for _, raw in _csv_rows(
            clean_rows,
            "clean_rows",
            {"landmark_id": ("landmark_id",), "images": ("images",)},
        )),
        seed,
        fallback_count,
        eligible_image_ids,
    )
    retained_landmarks = {candidate.landmark_id for candidate in clean}
    retained_images = {image_id for candidate in clean for image_id in candidate.image_ids}
    counts = {key: 0 for key in _COUNTER_KEYS}

    categories: dict[str, tuple[str, str, Mapping[str, Any]]] = {}
    for selected, raw in _csv_rows(
        category_rows,
        "category_rows",
        {"landmark_id": ("landmark_id",), "category": ("category",)},
    ):
        landmark_id = _landmark_id(selected["landmark_id"])
        if landmark_id not in retained_landmarks:
            continue
        category_url = _commons_category_url(selected["category"], "category")
        try:
            category_title = normalize_commons_category(category_url)
        except ValueError as exc:
            raise Gldv2AnnotationError(str(exc)) from exc
        frozen_raw = _canonical_raw_row(
            raw,
            {("landmark_id",): landmark_id, ("category",): category_url},
        )
        value = (category_url, category_title, frozen_raw)
        if landmark_id in categories:
            if categories[landmark_id] != value:
                raise Gldv2AnnotationError(
                    f"conflicting category rows for landmark_id {landmark_id}."
                )
            counts["duplicate_category"] += 1
            continue
        categories[landmark_id] = value

    trains: dict[str, tuple[str, str, Mapping[str, Any]]] = {}
    for selected, raw in _csv_rows(
        train_rows,
        "train_rows",
        {
            "image_id": ("id",),
            "original_url": ("url",),
            "landmark_id": ("landmark_id",),
        },
    ):
        image_id = _image_id(selected["image_id"])
        if image_id not in retained_images:
            continue
        landmark_id = _landmark_id(selected["landmark_id"])
        original_url = _upload_commons_url(selected["original_url"], "train.url")
        frozen_raw = _canonical_raw_row(
            raw,
            {
                ("id",): image_id,
                ("landmark_id",): landmark_id,
                ("url",): original_url,
            },
        )
        value = (landmark_id, original_url, frozen_raw)
        if image_id in trains:
            if trains[image_id] != value:
                raise Gldv2AnnotationError(f"conflicting train rows for image_id {image_id}.")
            counts["duplicate_train"] += 1
            continue
        trains[image_id] = value

    attributions: dict[str, tuple[Mapping[str, str], Mapping[str, Any]]] = {}
    for selected, raw in _csv_rows(
        attribution_rows,
        "attribution_rows",
        {
            "image_id": ("id",),
            "source_url": ("url",),
            "author": ("author",),
            "license": ("license",),
            "title": ("title",),
        },
    ):
        image_id = _image_id(selected["image_id"])
        if image_id not in retained_images:
            continue
        comparable = {
            "image_id": image_id,
            "source_url": selected["source_url"].strip(),
            "author": selected["author"].strip(),
            "license": selected["license"].strip(),
            "title": selected["title"].strip(),
        }
        frozen_raw = _canonical_raw_row(
            raw,
            {
                ("id",): image_id,
                ("url",): comparable["source_url"],
                ("author",): comparable["author"],
                ("license",): comparable["license"],
                ("title",): comparable["title"],
            },
        )
        if image_id in attributions:
            if (
                dict(attributions[image_id][0]) != comparable
                or attributions[image_id][1] != frozen_raw
            ):
                raise Gldv2AnnotationError(
                    f"conflicting attribution rows for image_id {image_id}."
                )
            counts["duplicate_attribution"] += 1
            continue
        attributions[image_id] = (MappingProxyType(comparable), frozen_raw)

    joined: list[JoinedLandmarkCandidate] = []
    for candidate in clean:
        category = categories.get(candidate.landmark_id)
        if category is None:
            counts["missing_category"] += 1
            continue
        category_url, category_title, _ = category
        clean_with_category = CleanLandmarkCandidate(
            candidate.landmark_id,
            candidate.image_ids,
            candidate.clean_row,
            category_url,
            category_title,
            category[2],
        )
        images: list[Gldv2ImageRecord] = []
        for image_id in candidate.image_ids:
            train = trains.get(image_id)
            if train is None:
                counts["missing_train"] += 1
                continue
            landmark_id, original_url, raw_train = train
            if landmark_id != candidate.landmark_id:
                raise Gldv2AnnotationError(
                    f"foreign landmark_id {landmark_id} for retained image_id {image_id}."
                )
            attribution_pair = attributions.get(image_id)
            if attribution_pair is None:
                counts["missing_attribution"] += 1
                continue
            selected_attribution, raw_attribution = attribution_pair
            attribution = _attribution_from_rows(
                original_url,
                selected_attribution,
                raw_attribution,
            )
            if attribution is None:
                counts["incomplete_attribution"] += 1
                continue
            images.append(
                Gldv2ImageRecord(
                    image_id,
                    landmark_id,
                    original_url,
                    attribution,
                    raw_train,
                    raw_attribution,
                )
            )
        if not images:
            counts["empty_landmark"] += 1
            continue
        joined.append(JoinedLandmarkCandidate(clean_with_category, tuple(images)))
    return Gldv2JoinResult(tuple(joined), counts)


def resolve_image_metadata(
    provider: ImageMetadataProvider,
    image_id: str,
    original_url: str,
    category: str,
) -> ResolvedImageMetadata:
    image_id = _image_id(image_id)
    original_url = _upload_commons_url(original_url, "original_url")
    category = _commons_category_url(category, "category")
    try:
        normalize_commons_category(category)
    except ValueError as exc:
        raise Gldv2AnnotationError(str(exc)) from exc
    resolve = getattr(provider, "resolve", None)
    if not callable(resolve):
        raise Gldv2AnnotationError("provider must expose callable resolve().")
    result = _mapping(resolve(image_id, original_url, category), "resolved metadata")
    raw_resolved_url = _upload_commons_url(
        result.get("resolved_url"),
        "resolved metadata.resolved_url",
    )
    resolved_url = _canonical_https(raw_resolved_url)
    source_url = _commons_file_url(
        result.get("source_url"),
        "resolved metadata.source_url",
    )
    return ResolvedImageMetadata(
        image_id=image_id,
        original_url=original_url,
        category_url=category,
        resolved_url=resolved_url,
        source_url=source_url,
        raw_metadata=result,
    )


def fetch_first_decodable(
    image_ids: Sequence[str],
    fetcher: Callable[[str], VerifiedLocalImage],
) -> FetchResult:
    values = tuple(_image_id(value) for value in _strict_sequence(image_ids, "image_ids"))
    if not values or len(set(values)) != len(values):
        raise Gldv2AnnotationError("image_ids must be nonempty and unique.")
    if not callable(fetcher):
        raise Gldv2AnnotationError("fetcher must be callable.")
    failures: list[FetchFailure] = []
    for image_id in values:
        try:
            local = fetcher(image_id)
        except RecoverableImageFetchError as exc:
            failures.append(FetchFailure(image_id, f"{type(exc).__name__}: {exc}"))
            continue
        if not isinstance(local, VerifiedLocalImage):
            raise Gldv2AnnotationError("fetcher must return VerifiedLocalImage.")
        if local.image_id != image_id:
            raise Gldv2AnnotationError("fetcher returned a mismatched image_id.")
        return FetchResult(local, tuple(failures))
    summary = "; ".join(f"{failure.image_id}: {failure.reason}" for failure in failures)
    raise Gldv2AnnotationError(f"all fallback images failed: {summary}")


def build_gldv2_root(
    candidate: JoinedLandmarkCandidate,
    image_record: Gldv2ImageRecord,
    resolved_metadata: ResolvedImageMetadata,
    linking_evidence: EntityLinkEvidence,
    local_image: VerifiedLocalImage,
    *,
    wikidata_label: str | None = None,
) -> CanonicalVisualRoot:
    if not isinstance(candidate, JoinedLandmarkCandidate):
        raise Gldv2AnnotationError("candidate must be a JoinedLandmarkCandidate.")
    if not isinstance(image_record, Gldv2ImageRecord):
        raise Gldv2AnnotationError("image_record must be a Gldv2ImageRecord.")
    if image_record not in candidate.images:
        raise Gldv2AnnotationError("image_record must belong to candidate.images.")
    if not isinstance(resolved_metadata, ResolvedImageMetadata):
        raise Gldv2AnnotationError(
            "resolved_metadata must be a ResolvedImageMetadata."
        )
    landmark_id = candidate.clean.landmark_id
    image_id = image_record.image_id
    category_url = candidate.clean.category_url
    category_title = candidate.clean.category_title
    if category_url is None or category_title is None or candidate.clean.category_row is None:
        raise Gldv2AnnotationError("candidate must retain joined category evidence.")
    if not isinstance(linking_evidence, EntityLinkEvidence):
        raise Gldv2AnnotationError("linking_evidence must be EntityLinkEvidence.")
    if (
        linking_evidence.method != "commons_p373_or_sitelink"
        or linking_evidence.source_value != category_url
        or linking_evidence.normalized_value != category_title
    ):
        raise Gldv2AnnotationError(
            "linking_evidence must exactly match Commons P373-or-sitelink evidence."
        )
    if not isinstance(local_image, VerifiedLocalImage):
        raise Gldv2AnnotationError("local_image must be a VerifiedLocalImage.")
    if local_image.image_id != image_id:
        raise Gldv2AnnotationError("local_image.image_id must match image_id.")
    if (
        resolved_metadata.image_id != image_id
        or resolved_metadata.original_url != image_record.original_url
        or resolved_metadata.category_url != category_url
    ):
        raise Gldv2AnnotationError(
            "resolved_metadata must match candidate and image_record evidence."
        )
    official_source_url = image_record.attribution["source_url"]
    if _canonical_https(resolved_metadata.source_url) != _canonical_https(
        official_source_url
    ):
        raise Gldv2AnnotationError(
            "provider source_url must match the official attribution URL."
        )
    for provider_value, official_field in (
        (resolved_metadata.author, "author"),
        (resolved_metadata.license, "license"),
        (resolved_metadata.title, "title"),
    ):
        if provider_value != image_record.attribution[official_field]:
            raise Gldv2AnnotationError(
                f"provider metadata must match official attribution {official_field}."
            )
    label = category_title if wikidata_label is None else _nonempty(
        wikidata_label,
        "wikidata_label",
    )
    return CanonicalVisualRoot(
        source_id="gldv2",
        image_id=image_id,
        image_url=resolved_metadata.resolved_url,
        image_path=local_image.path,
        image_sha256=local_image.sha256,
        image_width=local_image.width,
        image_height=local_image.height,
        image_attribution=image_record.attribution,
        visual_anchor={
            "landmark_id": landmark_id,
            "category_url": category_url,
            "category_title": category_title,
            "image_id": image_id,
        },
        scene_graph_path=(),
        root_entity_id=linking_evidence.wikidata_qid,
        root_entity_label=label,
        linking_evidence=linking_evidence,
        source_annotation={
            "clean": candidate.clean.clean_row,
            "category": candidate.clean.category_row,
            "train": image_record.train_row,
            "attribution": image_record.attribution_row,
            "provider_metadata": resolved_metadata.raw_metadata,
        },
    )


__all__ = [
    "CleanLandmarkCandidate",
    "FetchFailure",
    "FetchResult",
    "Gldv2AnnotationError",
    "Gldv2ImageRecord",
    "Gldv2JoinResult",
    "ImageMetadataProvider",
    "JoinedLandmarkCandidate",
    "RecoverableImageFetchError",
    "ResolvedImageMetadata",
    "VerifiedLocalImage",
    "build_gldv2_root",
    "fetch_first_decodable",
    "join_gldv2_metadata",
    "rank_clean_landmarks",
    "resolve_image_metadata",
]

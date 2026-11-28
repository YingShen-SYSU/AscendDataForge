#!/usr/bin/env python3
"""Selective, resumable orchestration for the VG + GLDv2 ReasoningVQA build.

The source adapters, Wikidata expansion, renderer, and quality validator remain
separate modules.  This module owns only acquisition safety and stage state.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from dataclasses import dataclass, fields, is_dataclass
from email.utils import parsedate_to_datetime
import hashlib
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Protocol
from urllib.parse import urlparse
import uuid

from PIL import Image, UnidentifiedImageError
import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from multimodal_data_processor.operations.generation.recipes.knowledge_reasoning_vqa_sources import (
    CanonicalVisualRoot,
)


STAGES = (
    "prepare-roots",
    "fetch-images",
    "expand-paths",
    "materialize",
    "validate",
    "report",
)
STAGE_ARTIFACT_NAMES = MappingProxyType(
    {
        "prepare-roots": "metadata-manifest.json",
        "fetch-images": "stages/02-fetch-images.json",
        "expand-paths": "stages/03-expand-paths.json",
        "materialize": "stages/04-materialize.json",
        "validate": "stages/05-validate.json",
        "report": "stages/06-report.json",
    }
)
SOURCE_IDS = ("visual_genome", "gldv2")
CODE_SCHEMA_VERSION = "reasoningvqa-vg-gldv2-acquisition-v1"
_VG_METADATA_URLS = MappingProxyType(
    {
        "image_data": "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip",
        "objects": "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/objects.json.zip",
        "relationships": "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/relationships.json.zip",
        "regions": "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/region_descriptions.json.zip",
        "question_answers": "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/question_answers.json.zip",
    }
)
_GLDV2_METADATA_URLS = MappingProxyType(
    {
        "train": "https://s3.amazonaws.com/google-landmark/metadata/train.csv",
        "train_clean": "https://s3.amazonaws.com/google-landmark/metadata/train_clean.csv",
        "train_attribution": "https://s3.amazonaws.com/google-landmark/metadata/train_attribution.csv",
        "train_label_to_category": "https://s3.amazonaws.com/google-landmark/metadata/train_label_to_category.csv",
    }
)
_SELECTIVE_IMAGE_HOSTS = frozenset(
    {
        "cs.stanford.edu",
        "visualgenome.org",
        "upload.wikimedia.org",
        "commons.wikimedia.org",
    }
)
_OFFICIAL_HTTP_HOSTS = frozenset(
    {
        *_SELECTIVE_IMAGE_HOSTS,
        "homes.cs.washington.edu",
        "s3.amazonaws.com",
        "query.wikidata.org",
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_ARCHIVE = re.compile(
    r"(?:vg_100k[^/]*\.zip|(?:^|/)images(?:\.zip|_[^/]*\.tar)|"
    r"(?:^|/)train[^/]*\.tar|images_[^/]*\.tar|\.tar(?:$|[?#]))",
    re.IGNORECASE,
)
_SECRET_KEY = re.compile(
    r"(?:password|passwd|secret|api[_-]?key|access[_-]?token)", re.I
)
_DESTINATION_LOCKS: dict[str, threading.Lock] = {}
_DESTINATION_LOCKS_GUARD = threading.Lock()


class ConfigError(ValueError):
    """Raised when a build configuration violates the frozen contract."""


class AcquisitionError(RuntimeError):
    """Raised when bounded selective acquisition cannot verify an artifact."""


class AcceptanceError(RuntimeError):
    """Raised with a stable reason and positive rejected-item count."""

    def __init__(self, message: str, *, reason: str, count: int) -> None:
        if type(reason) is not str or not reason:
            raise ValueError("acceptance reason must be nonempty.")
        if type(count) is not int or count <= 0:
            raise ValueError("acceptance count must be a positive exact integer.")
        super().__init__(message)
        self.reason = reason
        self.count = count


class ByteFetcher(Protocol):
    def fetch(self, url: str) -> bytes:
        """Return bounded bytes for one URL or raise AcquisitionError."""


def _http_url(value: Any, field_name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty HTTP(S) URL.")
    value = value.strip()
    parsed = urlparse(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"{field_name} must be a nonempty HTTP(S) URL.")
    return value


def _positive_exact_int(value: Any, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive exact integer.")
    return value


@dataclass(frozen=True)
class VerifiedImage:
    source_url: str
    path: Path
    sha256: str
    width: int
    height: int
    size_bytes: int

    def __post_init__(self) -> None:
        try:
            source_url = _http_url(self.source_url, "source_url")
            width = _positive_exact_int(self.width, "width")
            height = _positive_exact_int(self.height, "height")
            size_bytes = _positive_exact_int(self.size_bytes, "size_bytes")
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(self.path, Path):
            raise TypeError("path must be a pathlib.Path.")
        sha256 = self.sha256
        if type(sha256) is not str or _SHA256.fullmatch(sha256.lower()) is None:
            raise ValueError("sha256 must be 64 hexadecimal characters.")
        path = self.path.resolve()
        if not path.is_file() or path.stat().st_size != size_bytes:
            raise ValueError("path must reference the verified nonempty image file.")
        object.__setattr__(self, "source_url", source_url)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "sha256", sha256.lower())
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "size_bytes", size_bytes)


@dataclass(frozen=True)
class PipelineResult:
    accepted: bool
    rejection_counts: Mapping[str, int]
    artifact_paths: Mapping[str, Path]

    def __post_init__(self) -> None:
        if type(self.accepted) is not bool:
            raise TypeError("accepted must be an exact bool.")
        counts = dict(self.rejection_counts)
        if any(
            type(key) is not str or type(value) is not int or value < 0
            for key, value in counts.items()
        ):
            raise ValueError(
                "rejection_counts must map strings to nonnegative exact integers."
            )
        paths = dict(self.artifact_paths)
        if any(
            type(key) is not str or not isinstance(value, Path)
            for key, value in paths.items()
        ):
            raise TypeError("artifact_paths must map strings to pathlib.Path values.")
        object.__setattr__(self, "rejection_counts", MappingProxyType(counts))
        object.__setattr__(
            self,
            "artifact_paths",
            MappingProxyType({key: value.resolve() for key, value in paths.items()}),
        )


# All configuration defaults live here. Source acquisition metadata stays explicit.
_DEFAULT_CONFIG: Mapping[str, Any] = MappingProxyType(
    {
        "schema_version": 1,
        "test_mode": False,
        "seed": 20260713,
        "work_dir": "outputs/reasoningvqa_vg_gldv2",
        "cache_dir": "outputs/reasoningvqa_vg_gldv2/cache",
        "fetch": {
            "timeout_seconds": 20,
            "retries": 3,
            "concurrency": 8,
            "metadata_max_bytes": 1_500_000_000,
            "image_max_bytes": 40_000_000,
        },
        "wikidata": {
            "endpoint": "https://query.wikidata.org/sparql",
            "cache_version": "wikidata-2026-07",
        },
    }
)
_TOP_LEVEL_KEYS = frozenset((*_DEFAULT_CONFIG.keys(), "sources"))
_FETCH_KEYS = frozenset(_DEFAULT_CONFIG["fetch"])
_WIKIDATA_KEYS = frozenset(_DEFAULT_CONFIG["wikidata"])
_SOURCE_KEYS = frozenset(
    {
        "image_count",
        "min_qa",
        "hop_minima",
        "max_qa_per_image",
        "metadata_version",
        "metadata",
        "image_url_policy",
    }
)


def _strict_keys(value: Any, allowed: frozenset[str], path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise ConfigError(f"{path} must be a string-keyed mapping.")
    unknown = set(value) - allowed
    if unknown:
        raise ConfigError(f"{path} has unknown keys: {sorted(unknown)}")
    return value


def _scan_config_safety(
    value: Any, path: str = "config", active: set[int] | None = None
) -> None:
    if active is None:
        active = set()
    is_container = isinstance(value, (Mapping, list, tuple))
    identity = id(value)
    if is_container:
        if identity in active:
            raise ConfigError(f"cyclic config value at {path}.")
        active.add(identity)
    try:
        _scan_config_safety_inner(value, path, active)
    finally:
        if is_container:
            active.remove(identity)


def _scan_config_safety_inner(value: Any, path: str, active: set[int]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            normalized_key = re.sub(r"[^a-z0-9]+", "_", key_text.lower()).strip("_")
            if _SECRET_KEY.search(normalized_key):
                raise ConfigError(f"{path}.{key_text} cannot contain secrets.")
            if "image_archive" in normalized_key or normalized_key in {
                "images_zip",
                "tar_shards",
                "train_image_shards",
            }:
                raise ConfigError("full image archives are forbidden")
            _scan_config_safety(item, f"{path}.{key_text}", active)
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _scan_config_safety(item, f"{path}[{index}]", active)
        return
    if isinstance(value, str) and _FORBIDDEN_ARCHIVE.search(value):
        raise ConfigError("full image archives are forbidden")


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _exact_int_config(value: Any, path: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{path} must be an exact integer >= {minimum}.")
    return value


def _validate_metadata_urls(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "url":
                try:
                    _http_url(item, f"{path}.url")
                except ValueError as exc:
                    raise ConfigError(str(exc)) from exc
            _validate_metadata_urls(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_metadata_urls(item, f"{path}[{index}]")


def _validate_official_metadata(
    source_id: str,
    source: Mapping[str, Any],
) -> None:
    expected_urls = (
        _VG_METADATA_URLS if source_id == "visual_genome" else _GLDV2_METADATA_URLS
    )
    metadata = source["metadata"]
    if set(metadata) != {*expected_urls, "selective_images"}:
        raise ConfigError(f"sources.{source_id} official metadata keys are invalid.")
    expected_version = "1.2" if source_id == "visual_genome" else "gldv2"
    for name, expected_url in expected_urls.items():
        entry = metadata.get(name)
        if not isinstance(entry, Mapping):
            raise ConfigError(
                f"sources.{source_id}.{name} official metadata is invalid."
            )
        if set(entry) not in (
            {"url", "version", "digest_policy"},
            {"url", "version", "digest_policy", "sha256"},
        ):
            raise ConfigError(
                f"sources.{source_id}.{name} official metadata is invalid."
            )
        if (
            entry.get("url") != expected_url
            or entry.get("version") != expected_version
            or entry.get("digest_policy") != "record_sha256_after_download"
        ):
            raise ConfigError(f"sources.{source_id}.{name} official metadata drifted.")
        sha256 = entry.get("sha256")
        if sha256 is not None and (
            type(sha256) is not str or _SHA256.fullmatch(sha256.lower()) is None
        ):
            raise ConfigError(f"sources.{source_id}.{name}.sha256 is invalid.")
    selective = metadata["selective_images"]
    if not isinstance(selective, Mapping) or set(selective) != {"policy"}:
        raise ConfigError(f"sources.{source_id}.selective_images policy is invalid.")
    expected_policy = (
        "use_each_image_url_from_image_data_annotation"
        if source_id == "visual_genome"
        else "use_joined_train_csv_urls_only"
    )
    if selective.get("policy") != expected_policy:
        raise ConfigError(f"sources.{source_id}.selective_images policy drifted.")


def load_config(path_or_mapping: str | Path | Mapping[str, Any]) -> Mapping[str, Any]:
    """Load, validate, and recursively freeze the acquisition configuration."""
    if isinstance(path_or_mapping, (str, Path)):
        path = Path(path_or_mapping)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot load config {path}: {exc}") from exc
    elif isinstance(path_or_mapping, Mapping):
        raw = dict(path_or_mapping)
    else:
        raise ConfigError("config must be a path or mapping.")
    raw = _strict_keys(raw, _TOP_LEVEL_KEYS, "config")
    _scan_config_safety(raw)

    normalized: dict[str, Any] = {}
    for key, default in _DEFAULT_CONFIG.items():
        normalized[key] = raw.get(key, default)
    normalized["sources"] = raw.get("sources")

    if (
        normalized["schema_version"] != 1
        or type(normalized["schema_version"]) is not int
    ):
        raise ConfigError("schema_version must be the exact integer 1.")
    if type(normalized["test_mode"]) is not bool:
        raise ConfigError("test_mode must be an exact bool.")
    _exact_int_config(normalized["seed"], "seed", minimum=0)
    if not normalized["test_mode"] and normalized["seed"] != 20260713:
        raise ConfigError("formal seed must be exactly 20260713.")
    for key in ("work_dir", "cache_dir"):
        if type(normalized[key]) is not str or not normalized[key].strip():
            raise ConfigError(f"{key} must be a nonempty path string.")

    fetch = _strict_keys(normalized["fetch"], _FETCH_KEYS, "fetch")
    fetch_normalized = dict(_DEFAULT_CONFIG["fetch"])
    fetch_normalized.update(fetch)
    for key in _FETCH_KEYS:
        _exact_int_config(fetch_normalized[key], f"fetch.{key}")
    if fetch_normalized["timeout_seconds"] > 300:
        raise ConfigError("fetch.timeout_seconds must be <= 300.")
    if fetch_normalized["retries"] > 10:
        raise ConfigError("fetch.retries must be <= 10.")
    if fetch_normalized["concurrency"] > 64:
        raise ConfigError("fetch.concurrency must be <= 64.")
    normalized["fetch"] = fetch_normalized

    wikidata = _strict_keys(normalized["wikidata"], _WIKIDATA_KEYS, "wikidata")
    if set(wikidata) != _WIKIDATA_KEYS:
        raise ConfigError("wikidata requires endpoint and cache_version.")
    try:
        _http_url(wikidata["endpoint"], "wikidata.endpoint")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if (
        type(wikidata["cache_version"]) is not str
        or not wikidata["cache_version"].strip()
    ):
        raise ConfigError("wikidata.cache_version must be nonempty.")

    sources = normalized["sources"]
    if not isinstance(sources, Mapping) or set(sources) != set(SOURCE_IDS):
        raise ConfigError(f"sources must contain exactly {list(SOURCE_IDS)}.")
    normalized_sources: dict[str, Any] = {}
    for source_id in SOURCE_IDS:
        source = _strict_keys(sources[source_id], _SOURCE_KEYS, f"sources.{source_id}")
        if set(source) != _SOURCE_KEYS:
            missing = sorted(_SOURCE_KEYS - set(source))
            raise ConfigError(f"sources.{source_id} is missing keys: {missing}")
        count = _exact_int_config(
            source["image_count"], f"sources.{source_id}.image_count"
        )
        min_qa = _exact_int_config(source["min_qa"], f"sources.{source_id}.min_qa")
        max_qa = _exact_int_config(
            source["max_qa_per_image"], f"sources.{source_id}.max_qa_per_image"
        )
        hops = source["hop_minima"]
        if not isinstance(hops, Mapping) or set(hops) != {1, 2, 3}:
            raise ConfigError(
                f"sources.{source_id}.hop_minima must contain integer keys 1, 2, 3."
            )
        hop_minima = {
            hop: _exact_int_config(
                hops[hop], f"sources.{source_id}.hop_minima.{hop}", minimum=0
            )
            for hop in (1, 2, 3)
        }
        if not normalized["test_mode"]:
            if count != 1000:
                raise ConfigError(
                    f"sources.{source_id}.image_count must be exactly 1000."
                )
            if min_qa != 1200:
                raise ConfigError(f"sources.{source_id}.min_qa must be exactly 1200.")
            if hop_minima != {1: 250, 2: 250, 3: 50}:
                raise ConfigError(
                    f"sources.{source_id}.hop_minima must be exactly 250/250/50."
                )
            if max_qa != 3:
                raise ConfigError(
                    f"sources.{source_id}.max_qa_per_image must be exactly 3."
                )
        if max_qa > 3:
            raise ConfigError(f"sources.{source_id}.max_qa_per_image must be <= 3.")
        for key in ("metadata_version", "image_url_policy"):
            if type(source[key]) is not str or not source[key].strip():
                raise ConfigError(f"sources.{source_id}.{key} must be nonempty.")
        if not isinstance(source["metadata"], Mapping):
            raise ConfigError(f"sources.{source_id}.metadata must be a mapping.")
        _validate_metadata_urls(source["metadata"], f"sources.{source_id}.metadata")
        if not normalized["test_mode"]:
            _validate_official_metadata(source_id, source)
        normalized_sources[source_id] = {
            **source,
            "image_count": count,
            "min_qa": min_qa,
            "hop_minima": hop_minima,
            "max_qa_per_image": max_qa,
        }
    normalized["sources"] = normalized_sources
    return _freeze_json(normalized)


class RequestsByteFetcher:
    """Bounded HTTP byte fetcher with an injectable requests-like transport."""

    def __init__(
        self,
        *,
        timeout_seconds: int,
        retries: int,
        max_bytes: int,
        user_agent: str = "AscendDataForge-ReasoningVQA/1.0",
        allowed_hosts: Sequence[str] | None = None,
        transport: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.timeout_seconds = _positive_exact_int(timeout_seconds, "timeout_seconds")
        if type(retries) is not int or retries < 0 or retries > 10:
            raise ValueError("retries must be an exact integer from 0 through 10.")
        self.retries = retries
        self.max_bytes = _positive_exact_int(max_bytes, "max_bytes")
        if type(user_agent) is not str or not user_agent.strip():
            raise ValueError("user_agent must be nonempty.")
        if transport is None:
            import requests

            transport = requests.get
        self._transport = transport
        self._sleep = sleep
        self._headers = {"User-Agent": user_agent.strip()}
        self._allowed_hosts = (
            set(_OFFICIAL_HTTP_HOSTS)
            if allowed_hosts is None
            else {host.lower() for host in allowed_hosts}
        )

    def _retry_delay(self, response: Any, attempt: int) -> float:
        raw = getattr(response, "headers", {}).get("Retry-After")
        if raw is not None:
            try:
                return min(max(float(raw), 0.0), 30.0)
            except (TypeError, ValueError):
                try:
                    retry_at = parsedate_to_datetime(str(raw))
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
                    return min(max(seconds, 0.0), 30.0)
                except (TypeError, ValueError, OverflowError):
                    pass
        return float(min(2**attempt, 8))

    def fetch(self, url: str) -> bytes:
        try:
            url = _http_url(url, "url")
        except ValueError as exc:
            raise AcquisitionError(str(exc)) from exc
        original_host = (urlparse(url).hostname or "").lower()
        if original_host not in self._allowed_hosts:
            raise AcquisitionError("request URL host is not allowlisted.")
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            response = None
            retry_delay = float(min(2**attempt, 8))
            try:
                response = self._transport(
                    url=url,
                    timeout=self.timeout_seconds,
                    headers=self._headers,
                    stream=True,
                    allow_redirects=True,
                )
                status = getattr(response, "status_code", None)
                if status in {429, 500, 502, 503, 504}:
                    retry_delay = self._retry_delay(response, attempt)
                    raise AcquisitionError(f"HTTP status {status} for {url}.")
                if type(status) is not int or status < 200 or status >= 300:
                    raise ValueError(f"HTTP status {status} for {url}.")
                try:
                    final_url = _http_url(
                        getattr(response, "url", None), "response.url"
                    )
                except ValueError as exc:
                    raise AcquisitionError(str(exc)) from exc
                final_host = (urlparse(final_url).hostname or "").lower()
                if final_host != original_host or final_host not in self._allowed_hosts:
                    raise AcquisitionError("redirect target host is not allowlisted.")
                raw_length = getattr(response, "headers", {}).get("Content-Length")
                if raw_length is not None:
                    try:
                        content_length = int(raw_length)
                    except (TypeError, ValueError) as exc:
                        raise AcquisitionError(
                            "invalid Content-Length header."
                        ) from exc
                    if content_length < 0 or content_length > self.max_bytes:
                        raise AcquisitionError(
                            f"response exceeds maximum of {self.max_bytes} bytes."
                        )
                output = bytearray()
                for chunk in response.iter_content(
                    chunk_size=min(64 * 1024, self.max_bytes)
                ):
                    if not chunk:
                        continue
                    if not isinstance(chunk, bytes):
                        raise AcquisitionError(
                            "HTTP transport yielded non-byte content."
                        )
                    output.extend(chunk)
                    if len(output) > self.max_bytes:
                        raise AcquisitionError(
                            f"response exceeds maximum of {self.max_bytes} bytes."
                        )
                return bytes(output)
            except AcquisitionError as exc:
                last_error = exc
                if any(
                    marker in str(exc)
                    for marker in (
                        "exceeds maximum",
                        "Content-Length",
                        "redirect",
                        "response.url",
                    )
                ):
                    raise
            except ValueError as exc:
                raise AcquisitionError(str(exc)) from exc
            except Exception as exc:  # transport exceptions are retriable
                last_error = exc
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            if attempt < self.retries:
                self._sleep(retry_delay)
        raise AcquisitionError(f"failed to fetch {url}: {last_error}") from last_error


def _ensure_within(path: Path, root: Path) -> Path:
    root = root.resolve()
    candidate = path.resolve(strict=False)
    if candidate != root and root not in candidate.parents:
        raise AcquisitionError(f"destination must remain inside work directory {root}.")
    return candidate


def _decode_image(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise AcquisitionError(f"image decode failed: {exc}") from exc
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise AcquisitionError("decoded image dimensions must be positive.")
    return width, height


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_existing_image(
    source_url: str,
    path: Path,
    expected_sha256: str | None,
    max_bytes: int | None = None,
) -> VerifiedImage:
    size = path.stat().st_size
    if size <= 0:
        raise AcquisitionError("existing image is empty.")
    if max_bytes is not None and size > max_bytes:
        raise AcquisitionError(f"existing image exceeds maximum of {max_bytes} bytes.")
    sha256 = _sha256_file(path)
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise AcquisitionError("existing image sha256 does not match expected_sha256.")
    width, height = _decode_image(path)
    return VerifiedImage(source_url, path, sha256, width, height, size)


def _destination_lock(path: Path) -> threading.Lock:
    key = str(path)
    with _DESTINATION_LOCKS_GUARD:
        return _DESTINATION_LOCKS.setdefault(key, threading.Lock())


def fetch_verified_image(
    url: str,
    destination: str | Path,
    fetcher: ByteFetcher,
    expected_sha256: str | None = None,
    max_bytes: int = 40_000_000,
    *,
    work_dir: str | Path | None = None,
) -> VerifiedImage:
    """Fetch one image into a verified atomic final path, or resume it."""
    try:
        url = _http_url(url, "url")
    except ValueError as exc:
        raise AcquisitionError(str(exc)) from exc
    max_bytes = _positive_exact_int(max_bytes, "max_bytes")
    if expected_sha256 is not None:
        if (
            type(expected_sha256) is not str
            or _SHA256.fullmatch(expected_sha256.lower()) is None
        ):
            raise AcquisitionError("expected_sha256 must be 64 hexadecimal characters.")
        expected_sha256 = expected_sha256.lower()
    destination = Path(destination)
    if work_dir is not None:
        destination = _ensure_within(destination, Path(work_dir))
    else:
        destination = destination.resolve(strict=False)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with _destination_lock(destination):
        if destination.exists():
            try:
                return _validate_existing_image(
                    url, destination, expected_sha256, max_bytes
                )
            except AcquisitionError:
                # Keep the old path in place until a new image is fully verified.
                pass
        try:
            payload = fetcher.fetch(url)
        except Exception as exc:
            if isinstance(exc, AcquisitionError):
                raise
            raise AcquisitionError(f"image fetch failed: {exc}") from exc
        if not isinstance(payload, bytes):
            raise AcquisitionError("fetcher must return bytes.")
        if not payload:
            raise AcquisitionError("fetched image is empty.")
        if len(payload) > max_bytes:
            raise AcquisitionError(f"image exceeds maximum of {max_bytes} bytes.")
        sha256 = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and sha256 != expected_sha256:
            raise AcquisitionError(
                "fetched image sha256 does not match expected_sha256."
            )

        part = destination.with_name(
            f"{destination.name}.part.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}"
        )
        try:
            descriptor = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            width, height = _decode_image(part)
            os.replace(part, destination)
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except Exception as exc:
            part.unlink(missing_ok=True)
            if isinstance(exc, AcquisitionError):
                raise
            raise AcquisitionError(
                f"cannot atomically store verified image: {exc}"
            ) from exc
        return VerifiedImage(url, destination, sha256, width, height, len(payload))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name)) for field in fields(value)
        }
    if value is None or type(value) in {str, bool, int, float}:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable.")


def _atomic_write(path: Path, payload: bytes) -> None:
    path = path.resolve(strict=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        descriptor = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        part.unlink(missing_ok=True)


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            _jsonable(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def atomic_write_json(path: str | Path, value: Any) -> Path:
    path = Path(path)
    _atomic_write(path, _canonical_json_bytes(value))
    return path.resolve()


def atomic_write_jsonl(path: str | Path, rows: Iterable[Any]) -> Path:
    payload = b"".join(_canonical_json_bytes(row) for row in rows)
    path = Path(path)
    _atomic_write(path, payload)
    return path.resolve()


def _canonical_config_for_cache(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        key: value
        for key, value in config.items()
        if key not in {"work_dir", "cache_dir"}
    }


def build_cache_key(
    config: Mapping[str, Any],
    metadata_digests: Mapping[str, str],
    dependency_identity: Mapping[str, str] | None = None,
) -> str:
    if not isinstance(metadata_digests, Mapping) or any(
        type(key) is not str or type(value) is not str or not value
        for key, value in metadata_digests.items()
    ):
        raise ConfigError("metadata_digests must map strings to nonempty strings.")
    dependency_identity = {} if dependency_identity is None else dependency_identity
    if not isinstance(dependency_identity, Mapping) or any(
        type(key) is not str
        or not key
        or type(value) is not str
        or not value
        for key, value in dependency_identity.items()
    ):
        raise ConfigError(
            "dependency_identity must map nonempty strings to nonempty strings."
        )
    payload = {
        "code_schema_version": CODE_SCHEMA_VERSION,
        "config": _canonical_config_for_cache(config),
        "metadata_digests": metadata_digests,
        "dependency_identity": dict(sorted(dependency_identity.items())),
        "metadata_versions": {
            source_id: config["sources"][source_id]["metadata_version"]
            for source_id in SOURCE_IDS
        },
        "seed": config["seed"],
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _acceptance_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "test_mode": config["test_mode"],
        "source_ids": list(SOURCE_IDS),
        "image_count": {
            source_id: config["sources"][source_id]["image_count"]
            for source_id in SOURCE_IDS
        },
        "min_qa_per_source": {
            source_id: config["sources"][source_id]["min_qa"]
            for source_id in SOURCE_IDS
        },
        "hop_minima": {
            source_id: {
                str(hop): config["sources"][source_id]["hop_minima"][hop]
                for hop in (1, 2, 3)
            }
            for source_id in SOURCE_IDS
        },
        "max_qa_per_image": {
            source_id: config["sources"][source_id]["max_qa_per_image"]
            for source_id in SOURCE_IDS
        },
    }


def _metadata_manifest_digests(work_dir: Path) -> dict[str, str] | None:
    manifest = work_dir / STAGE_ARTIFACT_NAMES["prepare-roots"]
    try:
        raw = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    files = raw.get("metadata_files")
    if raw.get("status") != "pass" or not isinstance(files, list):
        return None
    digests: dict[str, str] = {}
    for entry in files:
        legacy_keys = {
            "source_id",
            "name",
            "url",
            "path",
            "sha256",
            "size_bytes",
        }
        content_keys = legacy_keys | {
            "expected_sha256",
            "actual_sha256",
            "content_path",
            "content_sha256",
            "content_size_bytes",
        }
        if not isinstance(entry, Mapping):
            return None
        entry_keys = frozenset(entry)
        if entry_keys not in {frozenset(legacy_keys), frozenset(content_keys)}:
            return None
        try:
            path = _ensure_within(Path(entry["path"]), work_dir)
        except (AcquisitionError, TypeError):
            return None
        if (
            not path.is_file()
            or path.stat().st_size <= 0
            or path.stat().st_size != entry["size_bytes"]
            or _sha256_file(path) != entry["sha256"]
        ):
            return None
        if entry_keys == content_keys:
            expected = entry["expected_sha256"]
            if (
                entry["actual_sha256"] != entry["sha256"]
                or (
                    expected is not None
                    and (
                        type(expected) is not str
                        or _SHA256.fullmatch(expected.lower()) is None
                        or expected.lower() != entry["actual_sha256"]
                    )
                )
            ):
                return None
            try:
                content_path = _ensure_within(Path(entry["content_path"]), work_dir)
            except (AcquisitionError, TypeError):
                return None
            if (
                not content_path.is_file()
                or content_path.stat().st_size <= 0
                or content_path.stat().st_size != entry["content_size_bytes"]
                or _sha256_file(content_path) != entry["content_sha256"]
            ):
                return None
        key = f"{entry['source_id']}:{entry['name']}"
        if key in digests:
            return None
        digests[key] = entry["sha256"]
    return digests


def _accepted_evidence_is_valid(
    outputs: Mapping[str, Any],
    config: Mapping[str, Any],
    work_dir: Path,
) -> bool:
    def valid_artifact_reference(value: Any) -> bool:
        if not isinstance(value, Mapping):
            return False
        artifact_path = value.get("path")
        expected_sha256 = value.get("sha256")
        if (
            type(artifact_path) is not str
            or type(expected_sha256) is not str
            or _SHA256.fullmatch(expected_sha256.lower()) is None
        ):
            return False
        try:
            resolved = _ensure_within(Path(artifact_path), work_dir)
        except (AcquisitionError, TypeError):
            return False
        return resolved.is_file() and _sha256_file(resolved) == expected_sha256.lower()

    validation = outputs["validate"]
    report = outputs["report"]
    authoritative_keys = (
        "input_qa",
        "selected_qa",
        "rejected_qa",
        "review_sample",
        "acceptance_report",
    )
    if any(
        not valid_artifact_reference(validation.get(key))
        for key in authoritative_keys
    ):
        return False
    if (
        not valid_artifact_reference(report.get("acceptance_report"))
        or report.get("acceptance_report") != validation.get("acceptance_report")
    ):
        return False
    prepare_files = outputs["prepare-roots"].get("metadata_files")
    if not isinstance(prepare_files, list) or not prepare_files:
        return False
    if not config["test_mode"] and len(prepare_files) != 9:
        return False
    selected = outputs["fetch-images"].get("selected_images")
    paths = outputs["expand-paths"].get("paths")
    materialized = outputs["materialize"]
    qa = materialized.get("qa_rows", materialized.get("qa"))
    if not isinstance(qa, Mapping):
        return False
    qa_artifact = materialized.get("qa") if "qa_rows" in materialized else None
    if qa_artifact is not None:
        if (
            not isinstance(qa_artifact, Mapping)
            or type(qa_artifact.get("path")) is not str
            or type(qa_artifact.get("sha256")) is not str
            or type(qa_artifact.get("row_count")) is not int
        ):
            return False
        try:
            qa_path = _ensure_within(Path(qa_artifact["path"]), work_dir)
        except (AcquisitionError, TypeError):
            return False
        if (
            not qa_path.is_file()
            or _sha256_file(qa_path) != qa_artifact["sha256"]
            or qa_artifact["row_count"]
            != sum(len(rows) for rows in qa.values())
        ):
            return False
    if any(
        not isinstance(value, Mapping) or set(value) != set(SOURCE_IDS)
        for value in (selected, paths, qa)
    ):
        return False

    observed_counts: dict[str, dict[str, int]] = {}
    for source_id in SOURCE_IDS:
        selected_rows = selected[source_id]
        path_rows = paths[source_id]
        qa_rows = qa[source_id]
        if not all(
            isinstance(rows, list) and rows
            for rows in (selected_rows, path_rows, qa_rows)
        ):
            return False
        expected_images = config["sources"][source_id]["image_count"]
        if len(selected_rows) != expected_images:
            return False
        image_ids: set[str] = set()
        for row in selected_rows:
            if not isinstance(row, Mapping) or set(row) != {
                "id",
                "path",
                "sha256",
                "width",
                "height",
            }:
                return False
            image_id = row["id"]
            if type(image_id) is not str or not image_id or image_id in image_ids:
                return False
            try:
                image_path = _ensure_within(Path(row["path"]), work_dir)
                decoded_width, decoded_height = _decode_image(image_path)
            except (AcquisitionError, TypeError):
                return False
            if (
                not image_path.is_file()
                or image_path.stat().st_size <= 0
                or type(row["sha256"]) is not str
                or _SHA256.fullmatch(row["sha256"].lower()) is None
                or _sha256_file(image_path) != row["sha256"].lower()
                or type(row["width"]) is not int
                or row["width"] <= 0
                or type(row["height"]) is not int
                or row["height"] <= 0
                or (row["width"], row["height"]) != (decoded_width, decoded_height)
            ):
                return False
            image_ids.add(image_id)
        covered = {
            row.get("image_id")
            for row in path_rows
            if isinstance(row, Mapping) and type(row.get("image_id")) is str
        }
        if not image_ids.issubset(covered):
            return False
        min_qa = config["sources"][source_id]["min_qa"]
        if len(qa_rows) < min_qa:
            return False
        hop_counts = {1: 0, 2: 0, 3: 0}
        image_qa_counts = {image_id: 0 for image_id in image_ids}
        for row in qa_rows:
            if (
                not isinstance(row, Mapping)
                or row.get("image_id") not in image_ids
                or type(row.get("hop")) is not int
                or row["hop"] not in {1, 2, 3}
            ):
                return False
            hop_counts[row["hop"]] += 1
            image_qa_counts[row["image_id"]] += 1
        if any(
            hop_counts[hop] < config["sources"][source_id]["hop_minima"][hop]
            for hop in (1, 2, 3)
        ):
            return False
        max_per_image = config["sources"][source_id]["max_qa_per_image"]
        if any(count > max_per_image for count in image_qa_counts.values()):
            return False
        observed_counts[source_id] = {
            "image_count": len(selected_rows),
            "qa_count": len(qa_rows),
        }
    report_counts = outputs["report"].get("source_counts")
    return isinstance(report_counts, Mapping) and dict(report_counts) == observed_counts


def load_valid_checkpoint(
    path: str | Path,
    expected_cache_key: str,
    config: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    config = load_config(config)
    path = Path(path).resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(raw, Mapping)
        or raw.get("cache_key") != expected_cache_key
        or type(raw.get("accepted")) is not bool
        or not isinstance(raw.get("rejection_counts"), Mapping)
        or raw.get("acceptance_contract") != _acceptance_contract(config)
    ):
        return None
    completed = raw.get("completed_stages")
    if not isinstance(completed, list) or not completed:
        return None
    if completed != list(STAGES[: len(completed)]):
        return None
    artifacts = raw.get("artifacts")
    if (
        not isinstance(artifacts, Mapping)
        or not artifacts
        or set(artifacts) != set(completed)
    ):
        return None
    decoded: dict[str, Any] = {}
    for stage, entry in artifacts.items():
        if not isinstance(entry, Mapping):
            return None
        artifact_path = entry.get("path")
        expected_sha = entry.get("sha256")
        if type(artifact_path) is not str or type(expected_sha) is not str:
            return None
        candidate = Path(artifact_path).resolve()
        if candidate != (path.parent / STAGE_ARTIFACT_NAMES[stage]).resolve():
            return None
        if path.parent != candidate and path.parent not in candidate.parents:
            return None
        if not candidate.is_file() or candidate.stat().st_size <= 0:
            return None
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected_sha:
            return None
        try:
            decoded[stage] = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        try:
            _validate_stage_output(stage, decoded[stage], config)
        except AcquisitionError:
            return None
    if "prepare-roots" in completed:
        manifest = path.parent / STAGE_ARTIFACT_NAMES["prepare-roots"]
        if (
            type(raw.get("metadata_manifest_sha256")) is not str
            or _sha256_file(manifest) != raw["metadata_manifest_sha256"]
            or _metadata_manifest_digests(path.parent) is None
        ):
            return None
    if raw["accepted"]:
        if completed != list(STAGES):
            return None
        rejection_counts = dict(raw["rejection_counts"])
        if any(reason != "not_selected" for reason in rejection_counts):
            return None
        for stage in ("validate", "report"):
            output = decoded.get(stage)
            if (
                not isinstance(output, Mapping)
                or output.get("status") != "pass"
                or output.get("accepted") is not True
            ):
                return None
        if decoded["validate"].get("rejection_counts") != rejection_counts:
            return None
        if not _accepted_evidence_is_valid(decoded, config, path.parent):
            return None
    return _freeze_json(raw)


def require_source_image_count(
    roots: Iterable[CanonicalVisualRoot],
    source_id: str,
    expected_count: int = 1000,
) -> tuple[CanonicalVisualRoot, ...]:
    expected_count = _positive_exact_int(expected_count, "expected_count")
    if source_id not in SOURCE_IDS:
        raise AcceptanceError(
            f"unknown source_id {source_id!r}.", reason="source_mismatch", count=1
        )
    roots = tuple(roots)
    if len(roots) < expected_count:
        raise AcceptanceError(
            f"{source_id} requires exactly {expected_count} verified images; got {len(roots)}.",
            reason="insufficient_images",
            count=expected_count - len(roots),
        )
    if len(roots) > expected_count:
        raise AcceptanceError(
            f"{source_id} requires exactly {expected_count} verified images; got {len(roots)}.",
            reason="excess_images",
            count=len(roots) - expected_count,
        )
    invalid_types = sum(not isinstance(root, CanonicalVisualRoot) for root in roots)
    if invalid_types:
        raise AcceptanceError(
            f"{source_id} roots must be CanonicalVisualRoot values.",
            reason="missing_or_invalid_file",
            count=invalid_types,
        )
    image_ids = [root.image_id for root in roots]
    duplicate_count = len(image_ids) - len(set(image_ids))
    if duplicate_count:
        raise AcceptanceError(
            f"{source_id} image IDs must be unique.",
            reason="duplicate",
            count=duplicate_count,
        )
    source_mismatches = sum(root.source_id != source_id for root in roots)
    if source_mismatches:
        raise AcceptanceError(
            f"{source_id} roots contain a different source_id.",
            reason="source_mismatch",
            count=source_mismatches,
        )
    missing = sum(
        not Path(root.image_path).is_file() or Path(root.image_path).stat().st_size <= 0
        for root in roots
    )
    if missing:
        raise AcceptanceError(
            f"{source_id} image paths are missing or empty.",
            reason="missing_or_invalid_file",
            count=missing,
        )
    hash_failures = sum(
        hashlib.sha256(Path(root.image_path).read_bytes()).hexdigest()
        != root.image_sha256
        for root in roots
    )
    if hash_failures:
        raise AcceptanceError(
            f"{source_id} image sha256 verification failed.",
            reason="hash",
            count=hash_failures,
        )
    decode_failures = 0
    for root in roots:
        path = Path(root.image_path)
        try:
            width, height = _decode_image(path)
        except AcquisitionError:
            decode_failures += 1
            continue
        if (width, height) != (root.image_width, root.image_height):
            decode_failures += 1
    if decode_failures:
        raise AcceptanceError(
            f"{source_id} image decode or dimensions verification failed.",
            reason="decode",
            count=decode_failures,
        )
    return roots


def write_selective_manifest(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    max_attempts: int = 4,
    allowed_hosts: Sequence[str] | None = None,
    work_dir: str | Path | None = None,
) -> Path:
    max_attempts = _positive_exact_int(max_attempts, "max_attempts")
    allowed = (
        set(_SELECTIVE_IMAGE_HOSTS)
        if allowed_hosts is None
        else {host.lower() for host in allowed_hosts}
    )
    normalized = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise AcquisitionError("selective manifest rows must be mappings.")
        required = {
            "candidate_rank",
            "candidate_id",
            "attempts",
            "selected",
            "attribution_ref",
        }
        if set(row) != required:
            raise AcquisitionError(
                f"selective manifest row keys must be {sorted(required)}."
            )
        rank = row["candidate_rank"]
        if type(rank) is not int or rank < 0:
            raise AcquisitionError(
                "candidate_rank must be a nonnegative exact integer."
            )
        candidate_id = row["candidate_id"]
        attribution_ref = row["attribution_ref"]
        if type(candidate_id) is not str or not candidate_id:
            raise AcquisitionError("candidate_id must be a nonempty string.")
        if type(attribution_ref) is not str or not attribution_ref:
            raise AcquisitionError("attribution_ref must be a nonempty string.")
        attempts = row["attempts"]
        if not isinstance(attempts, (list, tuple)) or not attempts:
            raise AcquisitionError("attempts must be a nonempty bounded sequence.")
        if len(attempts) > max_attempts:
            raise AcquisitionError(f"attempts exceed maximum of {max_attempts}.")
        successful_urls = []
        for attempt in attempts:
            if not isinstance(attempt, Mapping) or set(attempt) != {
                "url",
                "status",
                "failure_reason",
            }:
                raise AcquisitionError(
                    "attempt must contain url/status/failure_reason."
                )
            try:
                attempt_url = _http_url(attempt["url"], "attempt.url")
            except ValueError as exc:
                raise AcquisitionError(str(exc)) from exc
            if (urlparse(attempt_url).hostname or "").lower() not in allowed:
                raise AcquisitionError("attempt URL host is not allowed.")
            status = attempt["status"]
            reason = attempt["failure_reason"]
            if status == "success":
                if reason is not None:
                    raise AcquisitionError(
                        "successful attempt failure_reason must be null."
                    )
                successful_urls.append(attempt_url)
            elif status == "failed":
                if type(reason) is not str or not reason:
                    raise AcquisitionError("failed attempt requires a failure_reason.")
            else:
                raise AcquisitionError("attempt status must be success or failed.")
        selected = row["selected"]
        if selected is None:
            if successful_urls:
                raise AcquisitionError(
                    "selected cannot be null after a successful attempt."
                )
        else:
            selected_keys = {
                "id",
                "url",
                "path",
                "sha256",
                "width",
                "height",
                "attribution_ref",
            }
            if not isinstance(selected, Mapping) or set(selected) != selected_keys:
                raise AcquisitionError("selected image fields are invalid.")
            if selected["id"] != candidate_id:
                raise AcquisitionError("selected id must match candidate_id.")
            if selected["attribution_ref"] != attribution_ref:
                raise AcquisitionError("selected attribution_ref must match the row.")
            try:
                selected_url = _http_url(selected["url"], "selected.url")
            except ValueError as exc:
                raise AcquisitionError(str(exc)) from exc
            if selected_url not in successful_urls:
                raise AcquisitionError("selected URL must match a successful attempt.")
            sha256 = selected["sha256"]
            if type(sha256) is not str or _SHA256.fullmatch(sha256.lower()) is None:
                raise AcquisitionError(
                    "selected sha256 must be 64 hexadecimal characters."
                )
            for dimension in ("width", "height"):
                if type(selected[dimension]) is not int or selected[dimension] <= 0:
                    raise AcquisitionError(f"selected {dimension} must be positive.")
            if type(selected["path"]) is not str or not selected["path"]:
                raise AcquisitionError("selected path must be nonempty.")
            if work_dir is not None:
                _ensure_within(Path(selected["path"]), Path(work_dir))
        normalized.append(dict(row))
    ranks = [row["candidate_rank"] for row in normalized]
    if len(ranks) != len(set(ranks)):
        raise AcquisitionError("candidate ranks must be unique.")
    candidate_ids = [row["candidate_id"] for row in normalized]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise AcquisitionError("candidate IDs must be unique.")
    normalized.sort(key=lambda row: (row["candidate_rank"], str(row["candidate_id"])))
    return atomic_write_jsonl(path, normalized)


StageHandler = Callable[[dict[str, Any]], Mapping[str, Any]]


def _validate_stage_output(
    stage: str, output: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    if output.get("status") not in {"pass", "fail"}:
        raise AcquisitionError(f"{stage} output requires status pass/fail.")
    if stage == "prepare-roots":
        files = output.get("metadata_files")
        if not isinstance(files, list):
            raise AcquisitionError("prepare-roots requires metadata_files.")
        if not config["test_mode"] and len(files) != 9:
            raise AcquisitionError(
                "formal prepare-roots requires all 9 metadata files."
            )
    elif stage == "fetch-images" and not isinstance(
        output.get("selected_images"), Mapping
    ):
        raise AcquisitionError("fetch-images requires selected_images.")
    elif stage == "expand-paths" and not isinstance(output.get("paths"), Mapping):
        raise AcquisitionError("expand-paths requires paths.")
    elif stage == "materialize" and not isinstance(output.get("qa"), Mapping):
        raise AcquisitionError("materialize requires qa.")
    elif stage in {"validate", "report"}:
        if type(output.get("accepted")) is not bool:
            raise AcquisitionError(f"{stage} requires exact bool accepted.")
        if output["accepted"] != (output["status"] == "pass"):
            raise AcquisitionError(f"{stage} status and accepted are inconsistent.")
        if stage == "validate" and not isinstance(
            output.get("rejection_counts"), Mapping
        ):
            raise AcquisitionError("validate requires rejection_counts.")


@contextmanager
def _workdir_lock(work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    lock_path = work_dir / ".reasoningvqa.lock"
    if lock_path.is_symlink():
        raise AcquisitionError("work directory lock file cannot be a symlink.")
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise AcquisitionError(f"cannot open work directory lock: {exc}") from exc
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def run_stage(
    stage: str,
    context: dict[str, Any],
    handler: StageHandler,
) -> Mapping[str, Any]:
    if stage not in STAGES:
        raise ConfigError(f"unknown pipeline stage {stage!r}.")
    completed = context.setdefault("completed_stages", [])
    expected = list(STAGES[: STAGES.index(stage)])
    if completed != expected:
        raise ConfigError(
            f"stage {stage} requires completed stages {expected}; got {completed}."
        )
    output = handler(context)
    if not isinstance(output, Mapping):
        raise AcquisitionError(f"stage {stage} handler must return a mapping.")
    completed.append(stage)
    context.setdefault("outputs", {})[stage] = output
    return output


def _metadata_digests(config: Mapping[str, Any]) -> dict[str, str]:
    return {
        source_id: hashlib.sha256(
            _canonical_json_bytes(config["sources"][source_id]["metadata"])
        ).hexdigest()
        for source_id in SOURCE_IDS
    }


def _artifact_entry(path: Path) -> dict[str, str]:
    return {
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
    }


def _execute_stage_sequence_locked(
    config: str | Path | Mapping[str, Any],
    stages: Sequence[str],
    handlers: Mapping[str, StageHandler],
    dependency_identity: Mapping[str, str] | None = None,
) -> PipelineResult:
    """Execute a contiguous stage sequence with atomic durable checkpoints."""
    config = load_config(config)
    stages = tuple(stages)
    full_run_requested = stages == STAGES
    if not stages or any(stage not in STAGES for stage in stages):
        raise ConfigError("stages must be a nonempty sequence of known stages.")
    if any(stage not in handlers for stage in stages):
        raise ConfigError("every requested stage requires an injected handler.")
    work_dir = Path(config["work_dir"]).resolve()
    checkpoint_path = work_dir / "checkpoint.json"
    actual_digests = _metadata_manifest_digests(work_dir)
    cache_key = build_cache_key(
        config,
        _metadata_digests(config) if actual_digests is None else actual_digests,
        dependency_identity,
    )
    cached = load_valid_checkpoint(checkpoint_path, cache_key, config)

    completed: list[str] = []
    outputs: dict[str, Mapping[str, Any]] = {}
    artifact_paths: dict[str, Path] = {}
    rejection_counts: dict[str, int] = {}
    if cached is not None:
        completed = list(cached["completed_stages"])
        rejection_counts = dict(cached["rejection_counts"])
        for stage, entry in cached["artifacts"].items():
            artifact = Path(entry["path"])
            artifact_paths[stage] = artifact
            outputs[stage] = json.loads(artifact.read_text(encoding="utf-8"))
    elif stages[0] != STAGES[0]:
        raise AcquisitionError(
            f"missing valid checkpoint for stage {stages[0]}; run prepare-roots first."
        )

    if cached is not None and cached.get("accepted") is True:
        artifact_paths["checkpoint"] = checkpoint_path
        return PipelineResult(True, rejection_counts, artifact_paths)
    if full_run_requested and completed:
        stages = STAGES[len(completed) :]
        if not stages:
            artifact_paths["checkpoint"] = checkpoint_path
            return PipelineResult(False, rejection_counts, artifact_paths)
    expected_remaining = STAGES[len(completed) : len(completed) + len(stages)]
    if stages != expected_remaining:
        raise ConfigError(
            f"stage sequence must continue with {list(expected_remaining)}; got {list(stages)}."
        )

    context: dict[str, Any] = {
        "config": config,
        "completed_stages": completed,
        "outputs": outputs,
        "work_dir": work_dir,
        "cache_dir": Path(config["cache_dir"]).resolve(),
    }
    accepted = False
    for stage in stages:
        output = run_stage(stage, context, handlers[stage])
        _validate_stage_output(stage, output, config)
        if stage == "validate":
            if (
                output.get("status") not in {"pass", "fail"}
                or type(output.get("accepted")) is not bool
            ):
                raise AcquisitionError(
                    "validate must return status pass/fail and exact bool accepted."
                )
            stage_counts = output.get("rejection_counts", {})
            if not isinstance(stage_counts, Mapping):
                raise AcquisitionError("validate rejection_counts must be a mapping.")
            rejection_counts = dict(stage_counts)
        if stage == "report":
            validation = context["outputs"].get("validate", {})
            accepted = (
                validation.get("status") == "pass"
                and validation.get("accepted") is True
                and output.get("status") == "pass"
                and output.get("accepted") is True
                and not any(key != "not_selected" for key in rejection_counts)
            )
            if output.get("accepted") is True and not accepted:
                raise AcquisitionError(
                    "report cannot accept a pipeline that validation did not pass."
                )
        artifact = work_dir / STAGE_ARTIFACT_NAMES[stage]
        atomic_write_json(artifact, output)
        artifact_paths[stage] = artifact
        if stage == "prepare-roots":
            actual_digests = _metadata_manifest_digests(work_dir)
            if actual_digests is None:
                raise AcquisitionError("metadata manifest does not match actual files.")
            cache_key = build_cache_key(config, actual_digests, dependency_identity)
        artifact_hashes = {
            name: _artifact_entry(path) for name, path in artifact_paths.items()
        }
        atomic_write_json(
            checkpoint_path,
            {
                "cache_key": cache_key,
                "acceptance_contract": _acceptance_contract(config),
                "completed_stages": context["completed_stages"],
                "artifacts": artifact_hashes,
                "accepted": accepted,
                "rejection_counts": rejection_counts,
                "metadata_manifest_sha256": (
                    _sha256_file(work_dir / STAGE_ARTIFACT_NAMES["prepare-roots"])
                    if "prepare-roots" in context["completed_stages"]
                    else None
                ),
            },
        )
    artifact_paths["checkpoint"] = checkpoint_path
    return PipelineResult(accepted, rejection_counts, artifact_paths)


def execute_stage_sequence(
    config: str | Path | Mapping[str, Any],
    stages: Sequence[str],
    handlers: Mapping[str, StageHandler],
    *,
    dependency_identity: Mapping[str, str] | None = None,
) -> PipelineResult:
    normalized = load_config(config)
    work_dir = Path(normalized["work_dir"]).resolve()
    with _workdir_lock(work_dir):
        return _execute_stage_sequence_locked(
            normalized,
            stages,
            handlers,
            dependency_identity,
        )


def _run_pipeline_locked(
    config: str | Path | Mapping[str, Any],
    vg_adapter: Any = None,
    gldv2_adapter: Any = None,
    materializer: Any = None,
    *,
    handlers: Mapping[str, StageHandler] | None = None,
) -> PipelineResult:
    """Run all stages in order; quality policy remains an injected validator."""
    config = load_config(config)
    if handlers is None:
        raise ConfigError(
            "run_pipeline requires explicit stage handlers, including validator and report."
        )
    if set(handlers) != set(STAGES):
        raise ConfigError(f"handlers must contain exactly {list(STAGES)}.")
    work_dir = Path(config["work_dir"]).resolve()
    actual_digests = _metadata_manifest_digests(work_dir)
    cache_key = build_cache_key(
        config,
        _metadata_digests(config) if actual_digests is None else actual_digests,
    )
    checkpoint = work_dir / "checkpoint.json"
    cached = load_valid_checkpoint(checkpoint, cache_key, config)
    if (
        cached is not None
        and cached.get("accepted") is True
        and tuple(cached.get("completed_stages", ())) == STAGES
    ):
        cached_paths = {
            name: Path(entry["path"]) for name, entry in cached["artifacts"].items()
        }
        cached_paths["checkpoint"] = checkpoint
        return PipelineResult(
            True,
            cached.get("rejection_counts", {}),
            cached_paths,
        )
    context: dict[str, Any] = {
        "config": config,
        "completed_stages": [],
        "outputs": {},
        "work_dir": work_dir,
        "cache_dir": Path(config["cache_dir"]).resolve(),
    }
    artifact_paths: dict[str, Path] = {}
    rejection_counts: dict[str, int] = {}
    accepted = False

    for stage in STAGES:
        output = run_stage(stage, context, handlers[stage])
        _validate_stage_output(stage, output, config)
        artifact = work_dir / STAGE_ARTIFACT_NAMES[stage]
        atomic_write_json(artifact, output)
        artifact_paths[stage] = artifact
        if stage == "prepare-roots":
            actual_digests = _metadata_manifest_digests(work_dir)
            if actual_digests is None:
                raise AcquisitionError("metadata manifest does not match actual files.")
            cache_key = build_cache_key(config, actual_digests)
        if stage == "fetch-images":
            roots = output.get("roots")
            if not isinstance(roots, Mapping):
                raise AcquisitionError(
                    "fetch-images output must contain a roots mapping."
                )
            for source_id in SOURCE_IDS:
                source_roots = roots.get(source_id, ())
                expected = config["sources"][source_id]["image_count"]
                try:
                    require_source_image_count(source_roots, source_id, expected)
                except AcceptanceError as exc:
                    rejection_counts[f"{source_id}:{exc.reason}"] = exc.count
            if rejection_counts:
                break
        if stage == "validate":
            if (
                output.get("status") not in {"pass", "fail"}
                or type(output.get("accepted")) is not bool
                or output["accepted"] != (output["status"] == "pass")
            ):
                raise AcquisitionError(
                    "validate output must contain consistent status and accepted."
                )
            accepted = output["accepted"]
            stage_counts = output.get("rejection_counts", {})
            if not isinstance(stage_counts, Mapping):
                raise AcquisitionError("validate rejection_counts must be a mapping.")
            for key, value in stage_counts.items():
                if type(key) is not str or type(value) is not int or value < 0:
                    raise AcquisitionError(
                        "validate rejection_counts values are invalid."
                    )
                rejection_counts[key] = rejection_counts.get(key, 0) + value
        if stage == "report":
            if (
                output.get("status") not in {"pass", "fail"}
                or type(output.get("accepted")) is not bool
                or output["accepted"] != (output["status"] == "pass")
                or output["accepted"] != accepted
            ):
                raise AcquisitionError(
                    "report must reflect the validated acceptance status."
                )

    artifact_hashes = {
        name: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for name, path in artifact_paths.items()
    }
    atomic_write_json(
        checkpoint,
        {
            "cache_key": cache_key,
            "acceptance_contract": _acceptance_contract(config),
            "completed_stages": context["completed_stages"],
            "artifacts": artifact_hashes,
            "accepted": accepted and not rejection_counts,
            "rejection_counts": rejection_counts,
            "metadata_manifest_sha256": _sha256_file(
                work_dir / STAGE_ARTIFACT_NAMES["prepare-roots"]
            ),
        },
    )
    artifact_paths["checkpoint"] = checkpoint
    return PipelineResult(
        accepted and not rejection_counts, rejection_counts, artifact_paths
    )


def run_pipeline(
    config: str | Path | Mapping[str, Any],
    vg_adapter: Any = None,
    gldv2_adapter: Any = None,
    materializer: Any = None,
    *,
    handlers: Mapping[str, StageHandler] | None = None,
) -> PipelineResult:
    normalized = load_config(config)
    work_dir = Path(normalized["work_dir"]).resolve()
    with _workdir_lock(work_dir):
        return _run_pipeline_locked(
            normalized,
            vg_adapter,
            gldv2_adapter,
            materializer,
            handlers=handlers,
        )


def _positive_cli_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Selectively build ReasoningVQA from VG and GLDv2 (never full image archives)."
    )
    parser.add_argument(
        "command",
        choices=("run", *STAGES, "probe-vg", "probe-gldv2"),
        help="pipeline stage or bounded metadata-only probe",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).parents[2] / "configs/reasoningvqa_vg_gldv2.yaml"),
        help="strict YAML configuration",
    )
    parser.add_argument("--work-dir", help="override the work directory")
    parser.add_argument("--cache-dir", help="override the cache directory")
    parser.add_argument(
        "--wikidata-endpoint", help="override the Wikidata SPARQL endpoint"
    )
    parser.add_argument(
        "--wordnet-corpus-root",
        help="explicit WordNet 3.1 database directory used for P8814 linking",
    )
    parser.add_argument(
        "--gldv2-train-shard",
        help="explicit local official GLDv2 train TAR used as an image fallback",
    )
    parser.add_argument(
        "--gldv2-train-shard-md5",
        help="expected MD5 for --gldv2-train-shard",
    )
    parser.add_argument(
        "--gldv2-train-shard-sha256",
        help="expected SHA-256 for --gldv2-train-shard",
    )
    parser.add_argument(
        "--limit", type=_positive_cli_int, default=10, help="positive probe limit"
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="probe metadata only; never fetch images or TAR archives",
    )
    parser.add_argument(
        "--images-per-source",
        type=_positive_cli_int,
        help="bounded probe override applied to both sources",
    )
    parser.add_argument(
        "--min-qa-per-source",
        type=_positive_cli_int,
        help="bounded probe QA override applied to both sources",
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="enable non-formal acceptance thresholds for a bounded probe",
    )
    return parser


def _with_cli_overrides(
    config: Mapping[str, Any], args: argparse.Namespace
) -> Mapping[str, Any]:
    mutable = _jsonable(config)
    if args.work_dir:
        mutable["work_dir"] = args.work_dir
    if args.cache_dir:
        mutable["cache_dir"] = args.cache_dir
    if args.wikidata_endpoint:
        mutable["wikidata"]["endpoint"] = args.wikidata_endpoint
    if args.test_mode or args.images_per_source or args.min_qa_per_source:
        mutable["test_mode"] = True
    for source_id in SOURCE_IDS:
        if args.images_per_source:
            mutable["sources"][source_id]["image_count"] = args.images_per_source
        if args.min_qa_per_source:
            mutable["sources"][source_id]["min_qa"] = args.min_qa_per_source
        if args.images_per_source or args.min_qa_per_source:
            mutable["sources"][source_id]["hop_minima"] = {1: 1, 2: 1, 3: 1}
    return load_config(mutable)


def _read_jsonl(path: Path) -> list[Mapping[str, Any]]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise AcquisitionError(f"missing required artifact: {path}")
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AcquisitionError(f"invalid JSONL at {path}:{line_number}") from exc
        if not isinstance(row, Mapping):
            raise AcquisitionError(f"invalid JSONL row at {path}:{line_number}")
        rows.append(row)
    return rows


def _read_artifact_bytes(path: Path) -> bytes:
    with path.open("rb") as stream:
        return stream.read()


def _strict_jsonl_bytes(payload: bytes, path: Path) -> list[Mapping[str, Any]]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AcquisitionError(f"invalid UTF-8 JSONL at {path}") from exc
    if not text or any(not line.strip() for line in text.splitlines()):
        raise AcquisitionError(f"blank JSONL row at {path}")
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AcquisitionError(f"invalid JSONL at {path}:{line_number}") from exc
        if not isinstance(row, Mapping):
            raise AcquisitionError(f"invalid JSONL row at {path}:{line_number}")
        rows.append(row)
    return rows


def _verified_artifact_bytes(
    path: Path,
    expected_sha256: Any,
    reader: Callable[[Path], bytes],
) -> tuple[bytes, str]:
    try:
        payload = reader(path)
    except OSError as exc:
        raise AcquisitionError(f"cannot read artifact {path}: {exc}") from exc
    if type(payload) is not bytes:
        raise AcquisitionError("artifact_reader must return exact bytes.")
    digest = hashlib.sha256(payload).hexdigest()
    if type(expected_sha256) is not str or digest != expected_sha256:
        raise AcquisitionError(f"artifact checksum is invalid: {path}")
    return payload, digest


def _artifact_entry_from_bytes(path: Path, digest: str) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": digest}


def _partition_audit_is_valid(value: Mapping[str, Any]) -> bool:
    count = value.get("all_row_count")
    all_indices = value.get("all_input_indices")
    all_fingerprints = value.get("all_input_fingerprints")
    selected_indices = value.get("selected_input_indices")
    selected_fingerprints = value.get("selected_input_fingerprints")
    rejected = value.get("rejected_records")
    if (
        type(count) is not int
        or count < 0
        or all_indices != list(range(count))
        or not isinstance(all_fingerprints, list)
        or len(all_fingerprints) != count
        or any(
            type(item) is not str or _SHA256.fullmatch(item) is None
            for item in all_fingerprints
        )
        or not isinstance(selected_indices, list)
        or selected_indices != sorted(set(selected_indices))
        or not isinstance(selected_fingerprints, list)
        or len(selected_fingerprints) != len(selected_indices)
        or not isinstance(rejected, list)
    ):
        return False
    if any(
        type(index) is not int or not 0 <= index < count for index in selected_indices
    ):
        return False
    if selected_fingerprints != [all_fingerprints[index] for index in selected_indices]:
        return False
    rejected_indices: list[int] = []
    for record in rejected:
        if not isinstance(record, Mapping):
            return False
        index = record.get("input_index")
        if (
            type(index) is not int
            or not 0 <= index < count
            or record.get("fingerprint") != all_fingerprints[index]
            or not isinstance(record.get("issues"), list)
            or not record["issues"]
        ):
            return False
        rejected_indices.append(index)
    return (
        len(rejected_indices) == len(set(rejected_indices))
        and set(selected_indices).isdisjoint(rejected_indices)
        and set(selected_indices) | set(rejected_indices) == set(range(count))
    )


def make_quality_stage_handlers(
    contract: Any,
    *,
    manifest_rows: Iterable[Mapping[str, Any]]
    | Mapping[str, Iterable[Mapping[str, Any]]]
    | None = None,
    seed: int = 20260713,
    artifact_reader: Callable[[Path], bytes] = _read_artifact_bytes,
) -> dict[str, StageHandler]:
    """Build real validate/report handlers over materialized QA and fetch manifests."""
    from multimodal_data_processor.operations.generation.recipes.knowledge_reasoning_vqa_validation import (
        AcceptanceContract,
        AcceptanceError as QualityAcceptanceError,
        ValidationContext,
        build_acceptance_report,
        row_identity,
        select_quality_rows,
        validate_row,
    )

    if not isinstance(contract, AcceptanceContract):
        raise TypeError("contract must be an AcceptanceContract.")
    if type(seed) is not int:
        raise TypeError("seed must be an exact integer.")
    if not callable(artifact_reader):
        raise TypeError("artifact_reader must be callable.")

    def resolved_manifests(work_dir: Path) -> Any:
        if manifest_rows is not None:
            return manifest_rows
        return {
            source_id: _read_jsonl(
                work_dir / "manifests" / f"{source_id}-selective.jsonl"
            )
            for source_id in SOURCE_IDS
        }

    def validate(context: dict[str, Any]) -> Mapping[str, Any]:
        work_dir = Path(context["work_dir"]).resolve()
        materialize = context.get("outputs", {}).get("materialize", {})
        qa = materialize.get("qa") if isinstance(materialize, Mapping) else None
        if not isinstance(qa, Mapping) or type(qa.get("path")) is not str:
            raise AcquisitionError("materialize output must bind a QA JSONL artifact.")
        qa_path = Path(qa["path"]).resolve()
        payload, qa_digest = _verified_artifact_bytes(
            qa_path, qa.get("sha256"), artifact_reader
        )
        rows = _strict_jsonl_bytes(payload, qa_path)
        if type(qa.get("row_count")) is not int or qa["row_count"] != len(rows):
            raise AcquisitionError("materialized QA row_count is invalid.")
        manifests = resolved_manifests(work_dir)
        validation_context = ValidationContext(manifests, root_dir=work_dir)
        records = []
        identity_counts: dict[tuple[Any, ...], int] = {}
        for index, row in enumerate(rows):
            identity = row_identity(row)
            issues = validate_row(row, validation_context)
            fingerprint = hashlib.sha256(_canonical_json_bytes(row)).hexdigest()
            records.append((index, row, identity, fingerprint, issues))
            if not issues:
                identity_counts[identity] = identity_counts.get(identity, 0) + 1
        selected: list[dict[str, Any]] = []
        selection_failure: str | None = None
        try:
            selected = select_quality_rows(
                rows,
                contract,
                context=validation_context,
                seed=seed,
            )
        except QualityAcceptanceError as exc:
            selection_failure = str(exc)
        selected_fingerprints: dict[str, int] = {}
        for row in selected:
            fingerprint = hashlib.sha256(_canonical_json_bytes(row)).hexdigest()
            selected_fingerprints[fingerprint] = (
                selected_fingerprints.get(fingerprint, 0) + 1
            )
        rejected = []
        selected_indices = []
        for index, row, identity, fingerprint, issues in records:
            if not issues and selected_fingerprints.get(fingerprint, 0) > 0:
                selected_fingerprints[fingerprint] -= 1
                selected_indices.append(index)
                continue
            reasons = list(issues)
            if not reasons:
                reasons = [
                    "duplicate_identity"
                    if identity_counts.get(identity, 0) > 1
                    else "not_selected"
                ]
            rejected.append(
                {
                    "input_index": index,
                    "fingerprint": fingerprint,
                    "identity": _jsonable(identity),
                    "issues": sorted(set(reasons)),
                }
            )
        if len(selected_indices) + len(rejected) != len(rows):
            raise AcquisitionError("quality partition does not cover every input row.")
        rejection_counts: dict[str, int] = {}
        for rejected_row in rejected:
            for issue in rejected_row["issues"]:
                rejection_counts[issue] = rejection_counts.get(issue, 0) + 1
        if selection_failure is not None:
            rejection_counts[selection_failure] = 1
        rejection_histogram = dict(
            sorted(
                (key, value)
                for key, value in rejection_counts.items()
                if key != selection_failure
            )
        )
        report = build_acceptance_report(
            selected,
            manifests,
            contract,
            context=validation_context,
            rejected_rows=rejected,
            seed=seed,
        )
        all_input_indices = list(range(len(rows)))
        all_input_fingerprints = [record[3] for record in records]
        selected_input_indices = sorted(selected_indices)
        selected_input_fingerprints = [
            all_input_fingerprints[index] for index in selected_input_indices
        ]
        partition_audit = {
            "all_row_count": len(rows),
            "all_input_indices": all_input_indices,
            "all_input_fingerprints": all_input_fingerprints,
            "selected_input_indices": selected_input_indices,
            "selected_input_fingerprints": selected_input_fingerprints,
            "rejected_records": rejected,
        }
        if not _partition_audit_is_valid(partition_audit):
            raise AcquisitionError("quality partition audit is inconsistent.")
        report["partition_audit"] = _jsonable(partition_audit)
        for failure in report["failures"]:
            rejection_counts.setdefault(failure, 1)
        has_hard_rejection = any(
            issue != "not_selected"
            for rejected_row in rejected
            for issue in rejected_row["issues"]
        )
        accepted = (
            selection_failure is None
            and not has_hard_rejection
            and report["accepted"]
        )
        selected_path = atomic_write_jsonl(
            work_dir / "quality" / "selected-qa.jsonl", selected
        )
        rejected_path = atomic_write_jsonl(
            work_dir / "quality" / "rejected-qa.jsonl", rejected
        )
        review_path = atomic_write_jsonl(
            work_dir / "quality" / "review-sample.jsonl", report["review_rows"]
        )
        report_path = atomic_write_json(
            work_dir / "quality" / "acceptance-report.json", report
        )
        return {
            "status": "pass" if accepted else "fail",
            "accepted": bool(accepted),
            "rejection_counts": dict(sorted(rejection_counts.items())),
            "input_qa": _artifact_entry_from_bytes(qa_path, qa_digest),
            "selected_qa": _artifact_entry(selected_path),
            "rejected_qa": _artifact_entry(rejected_path),
            "review_sample": _artifact_entry(review_path),
            "acceptance_report": _artifact_entry(report_path),
            "all_row_count": len(rows),
            "all_input_indices": all_input_indices,
            "all_input_fingerprints": all_input_fingerprints,
            "selected_row_count": len(selected),
            "rejected_row_count": len(rejected),
            "selected_input_indices": selected_input_indices,
            "selected_input_fingerprints": selected_input_fingerprints,
            "rejected_records": rejected,
            "selected_identities": sorted(
                (_jsonable(row_identity(row)) for row in selected),
                key=lambda identity: _canonical_json_bytes(identity),
            ),
            "rejected_identities": sorted(
                (rejected_row["identity"] for rejected_row in rejected),
                key=lambda identity: _canonical_json_bytes(identity),
            ),
            "rejection_histogram": rejection_histogram,
            "review_row_count": len(report["review_rows"]),
        }

    def report(context: dict[str, Any]) -> Mapping[str, Any]:
        validation = context.get("outputs", {}).get("validate", {})
        if not isinstance(validation, Mapping):
            raise AcquisitionError("report requires validation output.")
        rejection_counts = validation.get("rejection_counts", {})
        accepted = (
            validation.get("status") == "pass"
            and validation.get("accepted") is True
            and isinstance(rejection_counts, Mapping)
            and not any(key != "not_selected" for key in rejection_counts)
        )
        report_entry = validation.get("acceptance_report")
        if not isinstance(report_entry, Mapping):
            raise AcquisitionError(
                "validation must bind an acceptance report artifact."
            )
        report_path = Path(report_entry.get("path", ""))
        report_bytes, _ = _verified_artifact_bytes(
            report_path, report_entry.get("sha256"), artifact_reader
        )
        try:
            report_payload = json.loads(report_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AcquisitionError("acceptance report JSON is invalid.") from exc
        if (
            not isinstance(report_payload, Mapping)
            or type(report_payload.get("accepted")) is not bool
        ):
            raise AcquisitionError("acceptance report accepted field is invalid.")
        all_count = validation.get("all_row_count")
        selected_count = validation.get("selected_row_count")
        rejected_count = validation.get("rejected_row_count")
        selected_identities = validation.get("selected_identities")
        rejected_identities = validation.get("rejected_identities")
        rejection_histogram = validation.get("rejection_histogram")
        if (
            not _partition_audit_is_valid(validation)
            or any(
                type(value) is not int or value < 0
                for value in (all_count, selected_count, rejected_count)
            )
            or selected_count + rejected_count != all_count
            or not isinstance(selected_identities, list)
            or len(selected_identities) != selected_count
            or not isinstance(rejected_identities, list)
            or len(rejected_identities) != rejected_count
            or not isinstance(rejection_histogram, Mapping)
            or any(
                type(key) is not str or type(value) is not int or value <= 0
                for key, value in rejection_histogram.items()
            )
            or sum(rejection_histogram.values()) < rejected_count
            or report_payload.get("input_row_count") != all_count
            or report_payload.get("selected_row_count") != selected_count
            or report_payload.get("rejected_row_count") != rejected_count
            or not isinstance(report_payload.get("selected_identities"), list)
            or not isinstance(report_payload.get("rejected_identities"), list)
            or sorted(
                report_payload.get("selected_identities", []),
                key=_canonical_json_bytes,
            )
            != sorted(selected_identities, key=_canonical_json_bytes)
            or sorted(
                report_payload.get("rejected_identities", []),
                key=_canonical_json_bytes,
            )
            != sorted(rejected_identities, key=_canonical_json_bytes)
            or report_payload.get("rejection_histogram")
            != dict(sorted(rejection_histogram.items()))
            or report_payload.get("partition_audit")
            != {
                key: validation[key]
                for key in (
                    "all_row_count",
                    "all_input_indices",
                    "all_input_fingerprints",
                    "selected_input_indices",
                    "selected_input_fingerprints",
                    "rejected_records",
                )
            }
        ):
            raise AcquisitionError("validation row counters are inconsistent.")
        if report_payload["accepted"] is not accepted:
            raise AcquisitionError("report acceptance disagrees with validation.")
        failures = sorted(
            {
                *report_payload.get("failures", []),
                *(key for key in rejection_counts if key != "not_selected"),
                *(key for key in rejection_histogram if key != "not_selected"),
            }
        )
        return {
            "status": "pass" if accepted else "fail",
            "accepted": accepted,
            "validation_status": validation.get("status"),
            "acceptance_report": dict(report_entry),
            "source_counts": report_payload.get("source_counts", {}),
            "review_ids": report_payload.get("review_ids", []),
            "failures": failures,
            "all_row_count": all_count,
            "all_input_indices": list(validation["all_input_indices"]),
            "all_input_fingerprints": list(validation["all_input_fingerprints"]),
            "selected_row_count": selected_count,
            "rejected_row_count": rejected_count,
            "selected_input_indices": list(validation["selected_input_indices"]),
            "selected_input_fingerprints": list(
                validation["selected_input_fingerprints"]
            ),
            "rejected_records": _jsonable(validation["rejected_records"]),
            "selected_identities": list(selected_identities),
            "rejected_identities": list(rejected_identities),
            "rejection_histogram": dict(sorted(rejection_histogram.items())),
            "validation_issue_histogram": report_payload.get(
                "validation_issue_histogram", {}
            ),
        }

    return {"validate": validate, "report": report}


def _quality_contract_from_config(config: Mapping[str, Any]) -> Any:
    from multimodal_data_processor.operations.generation.recipes.knowledge_reasoning_vqa_validation import (
        AcceptanceContract,
    )

    source_configs = [config["sources"][source] for source in SOURCE_IDS]
    fields_to_match = ("image_count", "min_qa", "hop_minima", "max_qa_per_image")
    if any(
        source_configs[0][field] != source_configs[1][field]
        for field in fields_to_match
    ):
        raise ConfigError(
            "quality acceptance thresholds must match across both sources."
        )
    return AcceptanceContract(
        images_per_source=source_configs[0]["image_count"],
        min_qa_per_source=source_configs[0]["min_qa"],
        min_hop_counts=source_configs[0]["hop_minima"],
        max_qa_per_image=source_configs[0]["max_qa_per_image"],
        min_review_per_source_hop=0 if config["test_mode"] else 30,
        test_mode=config["test_mode"],
    )


def _builtin_stage_handlers(
    config: Mapping[str, Any],
    *,
    wordnet_corpus_root: str | Path | None = None,
    gldv2_train_shard: str | Path | None = None,
    gldv2_train_shard_md5: str | None = None,
    gldv2_train_shard_sha256: str | None = None,
) -> dict[str, StageHandler]:
    from multimodal_data_processor.operations.generation.recipes.knowledge_reasoning_vqa_official_build import (
        default_official_build_dependencies,
        make_official_build_handlers,
    )

    quality_handlers = make_quality_stage_handlers(
        _quality_contract_from_config(config), seed=config["seed"]
    )
    work_dir = Path(config["work_dir"]).resolve()
    preseeded = [
        (source_id, name, entry, work_dir / "metadata" / source_id / name)
        for source_id in SOURCE_IDS
        for name, entry in config["sources"][source_id]["metadata"].items()
        if isinstance(entry, Mapping) and "url" in entry
    ]
    if wordnet_corpus_root is None and preseeded and all(
        path.is_file() and path.stat().st_size > 0
        for _, _, _, path in preseeded
    ):
        def prepare_preseeded(_context: dict[str, Any]) -> Mapping[str, Any]:
            return {
                "status": "pass",
                "metadata_files": [
                    {
                        "source_id": source_id,
                        "name": name,
                        "url": entry["url"],
                        "path": str(path.resolve()),
                        "sha256": _sha256_file(path),
                        "size_bytes": path.stat().st_size,
                    }
                    for source_id, name, entry, path in preseeded
                ],
            }

        def require_selective_manifests(_context: dict[str, Any]) -> Mapping[str, Any]:
            missing = next(
                (
                    work_dir / "manifests" / f"{source_id}-selective.jsonl"
                    for source_id in SOURCE_IDS
                    if not (
                        work_dir / "manifests" / f"{source_id}-selective.jsonl"
                    ).is_file()
                ),
                None,
            )
            if missing is not None:
                raise AcquisitionError(f"missing selective manifest: {missing}")
            raise AcquisitionError(
                "preseeded compatibility mode requires --wordnet-corpus-root "
                "for production source joining."
            )

        def unavailable(_context: dict[str, Any]) -> Mapping[str, Any]:
            raise AcquisitionError(
                "preseeded compatibility mode requires --wordnet-corpus-root."
            )
        return {
            "prepare-roots": prepare_preseeded,
            "fetch-images": require_selective_manifests,
            "expand-paths": unavailable,
            "materialize": unavailable,
            **quality_handlers,
        }

    dependencies = default_official_build_dependencies(
        config,
        wordnet_corpus_root=wordnet_corpus_root,
        gldv2_train_shard=gldv2_train_shard,
        gldv2_train_shard_md5=gldv2_train_shard_md5,
        gldv2_train_shard_sha256=gldv2_train_shard_sha256,
    )
    handlers = make_official_build_handlers(config, dependencies)
    return {**handlers, **quality_handlers}


def _probe_metadata(config: Mapping[str, Any], source_id: str, limit: int) -> int:
    metadata = config["sources"][source_id]["metadata"]
    rows = []
    metadata_names = [
        key
        for key in sorted(metadata)
        if isinstance(metadata[key], Mapping) and "url" in metadata[key]
    ]
    for key in metadata_names[:limit]:
        value = metadata[key]
        rows.append({"name": key, "metadata": _jsonable(value)})
    print(
        json.dumps(
            {"source": source_id, "metadata_only": True, "rows": rows}, sort_keys=True
        )
    )
    return 0


def _directory_content_sha256(root: str | Path) -> str:
    root = Path(root).resolve()
    if not root.is_dir():
        raise ConfigError(f"dependency directory does not exist: {root}")
    entries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ConfigError(f"dependency directory contains a symlink: {path}")
        if not path.is_file():
            continue
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    if not entries:
        raise ConfigError(f"dependency directory contains no files: {root}")
    return hashlib.sha256(_canonical_json_bytes(entries)).hexdigest()


def _runtime_dependency_identity(args: argparse.Namespace) -> dict[str, str]:
    if args.wordnet_corpus_root is None:
        identity = {"wordnet_3_1_source": "not_configured"}
    else:
        wordnet_root = Path(args.wordnet_corpus_root).resolve()
        identity = {
            "wordnet_3_1_path": str(wordnet_root),
            "wordnet_3_1_sha256": _directory_content_sha256(wordnet_root),
        }
    if args.gldv2_train_shard is None:
        identity["gldv2_image_source"] = "official_joined_urls"
        return identity
    if (
        args.gldv2_train_shard_md5 is None
        or args.gldv2_train_shard_sha256 is None
    ):
        raise ConfigError(
            "a local GLDv2 shard requires both expected MD5 and SHA-256."
        )
    identity.update(
        {
            "gldv2_shard_path": str(Path(args.gldv2_train_shard).resolve()),
            "gldv2_shard_md5": args.gldv2_train_shard_md5.lower(),
            "gldv2_shard_sha256": args.gldv2_train_shard_sha256.lower(),
        }
    )
    return identity


def main(
    argv: Sequence[str] | None = None,
    stage_handlers: Mapping[str, StageHandler] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.metadata_only and args.command not in {"probe-vg", "probe-gldv2"}:
        raise ConfigError("--metadata-only is only valid for probe-vg/probe-gldv2.")
    config = _with_cli_overrides(load_config(args.config), args)
    if args.command == "probe-vg":
        return _probe_metadata(config, "visual_genome", args.limit)
    if args.command == "probe-gldv2":
        return _probe_metadata(config, "gldv2", args.limit)
    if stage_handlers is not None:
        handlers = dict(stage_handlers)
        dependency_identity: Mapping[str, str] = {}
    else:
        handlers = _builtin_stage_handlers(
            config,
            wordnet_corpus_root=args.wordnet_corpus_root,
            gldv2_train_shard=args.gldv2_train_shard,
            gldv2_train_shard_md5=args.gldv2_train_shard_md5,
            gldv2_train_shard_sha256=args.gldv2_train_shard_sha256,
        )
        dependency_identity = _runtime_dependency_identity(args)
    stages = STAGES if args.command == "run" else (args.command,)
    result = execute_stage_sequence(
        config,
        stages,
        handlers,
        dependency_identity=dependency_identity,
    )
    print(
        json.dumps(
            {
                "accepted": result.accepted,
                "rejection_counts": dict(result.rejection_counts),
                "artifact_paths": {
                    key: str(value) for key, value in result.artifact_paths.items()
                },
            },
            sort_keys=True,
        )
    )
    return 2 if args.command == "run" and not result.accepted else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "STAGES",
    "STAGE_ARTIFACT_NAMES",
    "AcceptanceError",
    "AcquisitionError",
    "ByteFetcher",
    "ConfigError",
    "PipelineResult",
    "RequestsByteFetcher",
    "VerifiedImage",
    "atomic_write_json",
    "atomic_write_jsonl",
    "build_cache_key",
    "build_parser",
    "execute_stage_sequence",
    "fetch_verified_image",
    "load_config",
    "load_valid_checkpoint",
    "make_quality_stage_handlers",
    "main",
    "require_source_image_count",
    "run_pipeline",
    "run_stage",
    "write_selective_manifest",
]

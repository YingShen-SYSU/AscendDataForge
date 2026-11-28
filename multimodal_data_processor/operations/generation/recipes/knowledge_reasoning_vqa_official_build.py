"""Production boundaries for the selective Visual Genome + GLDv2 build.

The orchestration handlers in this module depend on small source-adapter,
metadata-download, claim-provider, and materializer protocols.  Online clients
are defaults, while tests and offline probes can inject deterministic doubles.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import time
from types import MappingProxyType
from typing import Any, Protocol
import unicodedata
from urllib.parse import unquote, urlparse
import zipfile

from PIL import Image
import requests

from .knowledge_reasoning_vqa_sources import (
    CanonicalVisualRoot,
    EntityLinkEvidence,
    SceneGraphEdge,
)
from .knowledge_reasoning_vqa_wikidata import (
    BatchCommonsCategoryResolver,
    BatchWordNetP8814Resolver,
    ClaimProvider,
    CommonsCategoryResolver,
    NormalizedClaim,
    WikidataQueryError,
    WikidataExpansionPolicy,
    WordNetEntityResolver,
    claims_to_path_record,
    expand_wikidata_paths,
)


_QID = re.compile(r"Q[0-9]+")
_PID = re.compile(r"P[0-9]+")
_ENTITY_URI = re.compile(r"https?://(?:www\.)?wikidata\.org/entity/(Q[0-9]+)")
_PROPERTY_URI = re.compile(r"https?://(?:www\.)?wikidata\.org/entity/(P[0-9]+)")
_RANKS = {
    "PreferredRank": "preferred",
    "NormalRank": "normal",
    "DeprecatedRank": "deprecated",
}
_TERMINAL_TYPES = (
    "wikidata_entity",
    "wikibase-item",
    "literal",
    "string",
    "quantity",
    "time",
    "url",
)
_LOW_INFORMATION_VG_ANSWERS = frozenset(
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
_GLDV2_TITLE_STOPWORDS = frozenset(
    {"and", "category", "file", "from", "image", "the", "view", "wiki"}
)
_GLDV2_LOCAL_DETAIL_MARKERS = (
    "chapel",
    "ceiling",
    "detail",
    "interior",
    "kapelle",
    "plaque",
    "relief",
    "stained glass",
    "vitrail",
    "window",
)
_AMBIGUOUS_VG_SCENE_LABELS = frozenset({"dry patch", "material"})


def _low_information_vg_answer(label: str) -> bool:
    normalized = " ".join(label.casefold().split())
    return normalized in _LOW_INFORMATION_VG_ANSWERS or normalized.startswith(
        "type of "
    )


def _normalized_words(value: str) -> set[str]:
    ascii_value = (
        unicodedata.normalize("NFKD", unquote(value))
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    return {
        token
        for token in re.findall(r"[a-z0-9]+", ascii_value)
        if len(token) >= 3 and token not in _GLDV2_TITLE_STOPWORDS
    }


def _gldv2_title_supports_category(category_title: str, file_title: str) -> bool:
    normalized_title = (
        unicodedata.normalize("NFKD", unquote(file_title))
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    normalized_title = " ".join(normalized_title.split())
    if normalized_title.startswith("file:"):
        normalized_title = normalized_title[5:].lstrip()
    if normalized_title.startswith("view from "):
        return False
    normalized_category = (
        unicodedata.normalize("NFKD", unquote(category_title))
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    if any(
        marker in normalized_title and marker not in normalized_category
        for marker in _GLDV2_LOCAL_DETAIL_MARKERS
    ):
        return False
    return bool(
        _normalized_words(category_title) & _normalized_words(normalized_title)
    )


def _path_has_same_label(
    root_label: str, path: Sequence[NormalizedClaim]
) -> bool:
    current = " ".join(root_label.casefold().split())
    for claim in path:
        tail = " ".join(claim.label.casefold().split())
        if current == tail:
            return True
        current = tail
    return False


class OfficialBuildError(RuntimeError):
    """Raised when an official build boundary cannot produce verified data."""


class NltkWordNet31Resolver:
    """Version-gated synset resolver for Wikidata P8814 (WordNet 3.1)."""

    def __init__(self, wordnet: Any) -> None:
        get_version = getattr(wordnet, "get_version", None)
        if not callable(get_version) or str(get_version()).strip() != "3.1":
            raise OfficialBuildError(
                "Wikidata P8814 requires an explicit WordNet 3.1 corpus; "
                "WordNet 3.0 offsets are not interchangeable."
            )
        if not callable(getattr(wordnet, "synset", None)):
            raise TypeError("wordnet must expose synset().")
        self.wordnet = wordnet
        resolution_errors: list[type[Exception]] = [
            AttributeError,
            LookupError,
            TypeError,
            ValueError,
        ]
        try:
            from nltk.corpus.reader.wordnet import WordNetError
        except ImportError:
            pass
        else:
            resolution_errors.append(WordNetError)
        self._resolution_errors = tuple(resolution_errors)

    def synset_id(self, synset_name: str) -> str:
        try:
            synset = self.wordnet.synset(synset_name)
            offset = synset.offset()
            part_of_speech = synset.pos()
        except self._resolution_errors as exc:
            raise OfficialBuildError(
                f"WordNet 3.1 could not resolve {synset_name!r}: {exc}"
            ) from exc
        if type(offset) is not int or not 0 <= offset <= 99_999_999:
            raise OfficialBuildError("WordNet 3.1 synset offset is invalid.")
        if part_of_speech not in {"n", "v", "a", "r", "s"}:
            raise OfficialBuildError("WordNet 3.1 synset part of speech is invalid.")
        return f"{offset:08d}-{part_of_speech}"


@dataclass(frozen=True)
class FetchedImage:
    image_id: str
    url: str
    path: Path
    sha256: str
    width: int
    height: int


class StreamingImageFetcher:
    def __init__(self, downloader: MetadataDownloader, max_bytes: int) -> None:
        self.downloader = downloader
        self.max_bytes = max_bytes

    def fetch(self, image_id: str, url: str, destination: Path) -> FetchedImage:
        downloaded = self.downloader.download(
            url, destination, max_bytes=self.max_bytes
        )
        return self.verify_downloaded(image_id, url, downloaded)

    def verify_downloaded(
        self, image_id: str, url: str, downloaded: DownloadedMetadata
    ) -> FetchedImage:
        try:
            with Image.open(downloaded.path) as image:
                image.verify()
            with Image.open(downloaded.path) as image:
                image.load()
                width, height = image.size
        except Exception as exc:
            downloaded.path.unlink(missing_ok=True)
            raise OfficialBuildError(f"image decode failed for {image_id}: {exc}") from exc
        if width <= 0 or height <= 0:
            raise OfficialBuildError(f"image dimensions are invalid for {image_id}.")
        return FetchedImage(
            image_id=image_id,
            url=url,
            path=downloaded.path,
            sha256=downloaded.sha256,
            width=width,
            height=height,
        )


@dataclass(frozen=True)
class DownloadedMetadata:
    path: Path
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise TypeError("path must be a pathlib.Path.")
        path = self.path.resolve()
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError("path must reference a nonempty downloaded file.")
        if type(self.sha256) is not str or re.fullmatch(
            r"[0-9a-f]{64}", self.sha256.lower()
        ) is None:
            raise ValueError("sha256 must contain 64 hexadecimal characters.")
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError("size_bytes must be a positive exact integer.")
        if path.stat().st_size != self.size_bytes:
            raise ValueError("size_bytes must match the downloaded file.")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "sha256", self.sha256.lower())


class MetadataDownloader(Protocol):
    def download(
        self,
        url: str,
        destination: Path,
        *,
        max_bytes: int,
        expected_sha256: str | None = None,
    ) -> DownloadedMetadata:
        """Atomically stream one bounded URL to destination."""


class RequestsStreamingDownloader:
    """Bounded requests downloader that never reads ``response.content``."""

    def __init__(
        self,
        *,
        timeout_seconds: float,
        retries: int,
        allowed_hosts: set[str] | frozenset[str],
        session: Any | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout_seconds <= 0 or retries < 0:
            raise ValueError("timeout_seconds and retries are invalid.")
        if not allowed_hosts:
            raise ValueError("allowed_hosts must be nonempty.")
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.allowed_hosts = frozenset(host.lower() for host in allowed_hosts)
        self.session = session if session is not None else requests.Session()
        self.sleeper = sleeper

    def download(
        self,
        url: str,
        destination: Path,
        *,
        max_bytes: int,
        expected_sha256: str | None = None,
    ) -> DownloadedMetadata:
        parsed = urlparse(url)
        if (
            parsed.scheme not in {"http", "https"}
            or (parsed.hostname or "").lower() not in self.allowed_hosts
        ):
            raise OfficialBuildError(f"download URL host is not allowed: {url}")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive exact integer.")
        if expected_sha256 is not None:
            if type(expected_sha256) is not str or re.fullmatch(
                r"[0-9a-f]{64}", expected_sha256.lower()
            ) is None:
                raise ValueError("expected_sha256 must contain 64 hexadecimal characters.")
            expected_sha256 = expected_sha256.lower()
        destination = Path(destination).expanduser().absolute()
        if destination.is_symlink():
            raise ValueError("download destination cannot be a symlink.")
        destination = destination.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and 0 < destination.stat().st_size <= max_bytes:
            existing_sha = _file_hash(destination, "sha256")
            if expected_sha256 is None or existing_sha == expected_sha256:
                return DownloadedMetadata(
                    destination, existing_sha, destination.stat().st_size
                )
        for attempt in range(self.retries + 1):
            response = None
            temporary: Path | None = None
            try:
                response = self.session.get(
                    url,
                    timeout=self.timeout_seconds,
                    stream=True,
                    allow_redirects=True,
                    headers={"User-Agent": "AscendDataForge-ReasoningVQA/1.0"},
                )
                status = getattr(response, "status_code", None)
                final_url = getattr(response, "url", url)
                final_host = (urlparse(final_url).hostname or "").lower()
                if final_host not in self.allowed_hosts:
                    raise OfficialBuildError(
                        f"download redirected to a disallowed host: {final_host}"
                    )
                if status in {429, 500, 502, 503, 504} and attempt < self.retries:
                    self.sleeper(0.1 * (2**attempt))
                    continue
                if type(status) is not int or not 200 <= status < 300:
                    raise OfficialBuildError(f"metadata HTTP status {status} for {url}")
                descriptor, name = tempfile.mkstemp(
                    dir=destination.parent,
                    prefix=f".{destination.name}.",
                    suffix=".tmp",
                )
                temporary = Path(name)
                digest = hashlib.sha256()
                size = 0
                with os.fdopen(descriptor, "wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > max_bytes:
                            raise OfficialBuildError(
                                f"download exceeds {max_bytes} bytes: {url}"
                            )
                        digest.update(chunk)
                        stream.write(chunk)
                    if size <= 0:
                        raise OfficialBuildError(f"download was empty: {url}")
                    stream.flush()
                    os.fsync(stream.fileno())
                if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                    raise OfficialBuildError(
                        f"download SHA-256 mismatch for {url}: "
                        f"expected {expected_sha256}, got {digest.hexdigest()}"
                    )
                os.replace(temporary, destination)
                temporary = None
                return DownloadedMetadata(destination, digest.hexdigest(), size)
            except requests.RequestException as exc:
                if attempt >= self.retries:
                    raise OfficialBuildError(f"download failed for {url}: {exc}") from exc
                self.sleeper(0.1 * (2**attempt))
            finally:
                if response is not None:
                    response.close()
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        raise AssertionError("bounded download retry loop exhausted")


class Gldv2TrainShard:
    """Verified read-only index over one explicit official GLDv2 train TAR."""

    _MEMBER = re.compile(
        r"([0-9a-f])/([0-9a-f])/([0-9a-f])/([0-9a-f]{16})\.jpg"
    )

    def __init__(
        self,
        path: str | Path,
        *,
        expected_md5: str | None = None,
        expected_sha256: str | None = None,
        max_member_bytes: int,
    ) -> None:
        self.path = Path(path).expanduser().absolute()
        if (
            self.path.is_symlink()
            or not self.path.is_file()
            or self.path.stat().st_size <= 0
        ):
            raise ValueError("GLDv2 train shard must be a nonempty regular file.")
        self.path = self.path.resolve()
        if type(max_member_bytes) is not int or max_member_bytes <= 0:
            raise ValueError("max_member_bytes must be a positive exact integer.")
        self.max_member_bytes = max_member_bytes
        md5 = _file_hash(self.path, "md5")
        sha256 = _file_hash(self.path, "sha256")
        if expected_md5 is not None and md5 != expected_md5.lower():
            raise ValueError("GLDv2 train shard MD5 mismatch.")
        if expected_sha256 is not None and sha256 != expected_sha256.lower():
            raise ValueError("GLDv2 train shard SHA-256 mismatch.")
        members: dict[str, tuple[str, int]] = {}
        try:
            with tarfile.open(self.path, mode="r:") as archive:
                for member in archive:
                    if not member.isreg():
                        raise ValueError(
                            "GLDv2 train shard members must all be regular files."
                        )
                    match = self._MEMBER.fullmatch(member.name)
                    if match is None or ".." in PurePosixPath(member.name).parts:
                        raise ValueError("GLDv2 train shard member path is invalid.")
                    image_id = match.group(4)
                    if tuple(image_id[:3]) != match.groups()[:3]:
                        raise ValueError(
                            "GLDv2 train shard member path does not match image_id."
                        )
                    if not 0 < member.size <= max_member_bytes:
                        raise ValueError("GLDv2 train shard member exceeds size bound.")
                    if image_id in members:
                        raise ValueError("GLDv2 train shard contains duplicate image_id.")
                    members[image_id] = (member.name, member.size)
        except tarfile.TarError as exc:
            raise ValueError(f"invalid GLDv2 train shard: {exc}") from exc
        if not members:
            raise ValueError("GLDv2 train shard contains no images.")
        self._members = MappingProxyType(members)
        self.eligible_image_ids = frozenset(members)
        self.md5 = md5
        self.sha256 = sha256

    def extract(self, image_id: str, destination: str | Path) -> DownloadedMetadata:
        if image_id not in self._members:
            raise KeyError(f"image_id is not present in GLDv2 train shard: {image_id}")
        member_name, expected_size = self._members[image_id]
        destination = Path(destination).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
        )
        temporary = Path(name)
        digest = hashlib.sha256()
        size = 0
        try:
            with tarfile.open(self.path, mode="r:") as archive:
                member = archive.getmember(member_name)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("GLDv2 train shard member cannot be read.")
                with source, os.fdopen(descriptor, "wb") as target:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > self.max_member_bytes:
                            raise ValueError(
                                "GLDv2 train shard member exceeded size bound."
                            )
                        digest.update(chunk)
                        target.write(chunk)
                    target.flush()
                    os.fsync(target.fileno())
            if size != expected_size:
                raise ValueError("GLDv2 train shard member size mismatch.")
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return DownloadedMetadata(destination, digest.hexdigest(), size)


def safe_extract_single_zip_member(
    archive_path: str | Path,
    destination: str | Path,
    *,
    max_bytes: int,
) -> Path:
    """Atomically extract the sole regular top-level file in a VG ZIP."""
    archive_path = Path(archive_path).resolve()
    destination = Path(destination).resolve()
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive exact integer.")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if len(members) != 1:
                raise ValueError("VG metadata ZIP must contain exactly one file.")
            member = members[0]
            member_path = PurePosixPath(member.filename)
            unix_mode = member.external_attr >> 16
            if (
                len(member_path.parts) != 1
                or member_path.name in {"", ".", ".."}
                or (unix_mode & 0o170000) == 0o120000
            ):
                raise ValueError("VG metadata ZIP member must be one plain file name.")
            if member.file_size <= 0 or member.file_size > max_bytes:
                raise ValueError("VG metadata ZIP member size is invalid.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
            )
            temporary = Path(name)
            size = 0
            try:
                with os.fdopen(descriptor, "wb") as target, archive.open(member) as source:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > max_bytes:
                            raise ValueError("VG metadata ZIP member exceeded its bound.")
                        target.write(chunk)
                    target.flush()
                    os.fsync(target.fileno())
                if size != member.file_size:
                    raise ValueError("VG metadata ZIP member size changed while reading.")
                os.replace(temporary, destination)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
    except zipfile.BadZipFile as exc:
        raise ValueError(f"invalid VG metadata ZIP: {archive_path}") from exc
    return destination


class CachedSparqlClaimProvider:
    """Normalize statement-rank SPARQL bindings and cache them atomically."""

    def __init__(
        self,
        client: Any,
        cache_dir: str | Path,
        cache_version: str,
        *,
        prefetch_batch_size: int = 16,
    ) -> None:
        if not callable(getattr(client, "query", None)):
            raise TypeError("client must expose query().")
        if type(cache_version) is not str or not cache_version.strip():
            raise ValueError("cache_version must be nonempty.")
        if (
            isinstance(prefetch_batch_size, bool)
            or not isinstance(prefetch_batch_size, int)
            or prefetch_batch_size <= 0
        ):
            raise ValueError("prefetch_batch_size must be a positive integer.")
        self.client = client
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_version = cache_version.strip()
        self.prefetch_batch_size = prefetch_batch_size
        self._memory_cache: dict[
            tuple[str, str], tuple[NormalizedClaim, ...]
        ] = {}

    def claims(self, entity_qid: str, property_id: str) -> tuple[NormalizedClaim, ...]:
        pair = self._validated_pair(entity_qid, property_id)
        if pair in self._memory_cache:
            return self._memory_cache[pair]
        cache_path = self._cache_path(*pair)
        cached = self._read_cache(cache_path)
        if cached is not None:
            self._memory_cache[pair] = cached
            return cached
        bindings = self.client.query(_claim_query(*pair))
        if not isinstance(bindings, list):
            raise OfficialBuildError("SPARQL claim query must return a binding list.")
        claims = self._normalize_pair_bindings(pair, bindings)
        _atomic_json(cache_path, [asdict(claim) for claim in claims])
        self._memory_cache[pair] = claims
        return claims

    def prefetch(self, entity_property_pairs: Sequence[tuple[str, str]]) -> None:
        """Populate per-pair caches with bounded portable SPARQL queries."""
        if isinstance(entity_property_pairs, (str, bytes)) or not isinstance(
            entity_property_pairs, Sequence
        ):
            raise ValueError("entity_property_pairs must be a non-string sequence.")
        unique_pairs: set[tuple[str, str]] = set()
        for pair in entity_property_pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("each entity-property pair must contain two strings.")
            unique_pairs.add(self._validated_pair(pair[0], pair[1]))
        pairs = tuple(sorted(unique_pairs))
        missing: list[tuple[str, str]] = []
        for pair in pairs:
            if pair in self._memory_cache:
                continue
            cached = self._read_cache(self._cache_path(*pair))
            if cached is None:
                missing.append(pair)
            else:
                self._memory_cache[pair] = cached
        for offset in range(0, len(missing), self.prefetch_batch_size):
            chunk = tuple(missing[offset : offset + self.prefetch_batch_size])
            self._prefetch_chunk(chunk)

    def _prefetch_chunk(self, chunk: tuple[tuple[str, str], ...]) -> None:
        try:
            bindings = self.client.query(_claims_many_query(chunk))
        except WikidataQueryError:
            if len(chunk) == 1:
                self.claims(*chunk[0])
                return
            midpoint = len(chunk) // 2
            self._prefetch_chunk(chunk[:midpoint])
            self._prefetch_chunk(chunk[midpoint:])
            return
        if not isinstance(bindings, list):
            raise OfficialBuildError("SPARQL claim prefetch must return a binding list.")
        grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {
            pair: [] for pair in chunk
        }
        for binding in bindings:
            pair = _pair_from_binding(binding)
            if pair not in grouped:
                raise OfficialBuildError(
                    "SPARQL claim prefetch returned an unrequested entity-property pair."
                )
            grouped[pair].append(binding)
        normalized = {
            pair: self._normalize_pair_bindings(pair, grouped[pair]) for pair in chunk
        }
        for pair in chunk:
            claims = normalized[pair]
            _atomic_json(self._cache_path(*pair), [asdict(claim) for claim in claims])
            self._memory_cache[pair] = claims

    @staticmethod
    def _validated_pair(entity_qid: str, property_id: str) -> tuple[str, str]:
        if (
            type(entity_qid) is not str
            or type(property_id) is not str
            or _QID.fullmatch(entity_qid) is None
            or _PID.fullmatch(property_id) is None
        ):
            raise ValueError("entity_qid/property_id are invalid.")
        return entity_qid, property_id

    def _cache_path(self, entity_qid: str, property_id: str) -> Path:
        identity = json.dumps(
            [self.cache_version, entity_qid, property_id], separators=(",", ":")
        ).encode("utf-8")
        return self.cache_dir / f"{hashlib.sha256(identity).hexdigest()}.json"

    @staticmethod
    def _read_cache(cache_path: Path) -> tuple[NormalizedClaim, ...] | None:
        if cache_path.is_file():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                return tuple(NormalizedClaim(**item) for item in payload)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise OfficialBuildError(f"invalid claim cache {cache_path}: {exc}") from exc
        return None

    @staticmethod
    def _normalize_pair_bindings(
        pair: tuple[str, str], bindings: Sequence[Mapping[str, Any]]
    ) -> tuple[NormalizedClaim, ...]:
        entity_qid, property_id = pair
        return tuple(
            sorted(
                (_claim_from_binding(entity_qid, property_id, binding) for binding in bindings),
                key=lambda claim: (
                    claim.subject_qid,
                    claim.property_id,
                    claim.rank,
                    claim.value_type,
                    claim.value,
                ),
            )
        )


def _claim_query(entity_qid: str, property_id: str) -> str:
    return f"""
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?value ?valueLabel ?propertyLabel ?rank WHERE {{
  wd:{entity_qid} p:{property_id} ?statement .
  ?statement ps:{property_id} ?value ; wikibase:rank ?rank .
  wd:{property_id} rdfs:label ?propertyLabel .
  FILTER(LANG(?propertyLabel) = "en")
  OPTIONAL {{
    ?value rdfs:label ?rawValueLabel .
    FILTER(LANG(?rawValueLabel) = "en")
  }}
  FILTER(!isIRI(?value) || BOUND(?rawValueLabel))
  BIND(COALESCE(?rawValueLabel, STR(?value)) AS ?valueLabel)
}}
""".strip()


def _claims_many_query(pairs: Sequence[tuple[str, str]]) -> str:
    if not pairs:
        raise ValueError("claim prefetch query requires at least one pair.")
    values = "\n    ".join(
        f"(wd:{entity_qid} wd:{property_id})"
        for entity_qid, property_id in pairs
    )
    return f"""
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?subject ?property ?value ?valueLabel ?propertyLabel ?rank WHERE {{
  VALUES (?subject ?property) {{
    {values}
  }}
  ?property wikibase:claim ?claimPredicate ;
            wikibase:statementProperty ?statementPredicate .
  ?subject ?claimPredicate ?statement .
  ?statement ?statementPredicate ?value ; wikibase:rank ?rank .
  ?property rdfs:label ?propertyLabel .
  FILTER(LANG(?propertyLabel) = "en")
  OPTIONAL {{
    ?value rdfs:label ?rawValueLabel .
    FILTER(LANG(?rawValueLabel) = "en")
  }}
  FILTER(!isIRI(?value) || BOUND(?rawValueLabel))
  BIND(COALESCE(?rawValueLabel, STR(?value)) AS ?valueLabel)
}}
""".strip()


def _pair_from_binding(binding: Mapping[str, Any]) -> tuple[str, str]:
    if not isinstance(binding, Mapping):
        raise OfficialBuildError("SPARQL claim binding must be a mapping.")
    subject_uri = _binding_text(binding, "subject")
    property_uri = _binding_text(binding, "property")
    subject_match = _ENTITY_URI.fullmatch(subject_uri)
    property_match = _PROPERTY_URI.fullmatch(property_uri)
    if subject_match is None or property_match is None:
        raise OfficialBuildError(
            "SPARQL claim prefetch returned an invalid subject/property URI."
        )
    return subject_match.group(1), property_match.group(1)


def _binding_text(binding: Mapping[str, Any], key: str) -> str:
    value = binding.get(key)
    if not isinstance(value, Mapping) or type(value.get("value")) is not str:
        raise OfficialBuildError(f"SPARQL binding requires {key}.value.")
    return value["value"].strip()


def _claim_from_binding(
    entity_qid: str, property_id: str, binding: Mapping[str, Any]
) -> NormalizedClaim:
    if not isinstance(binding, Mapping):
        raise OfficialBuildError("SPARQL claim binding must be a mapping.")
    value_binding = binding.get("value")
    if not isinstance(value_binding, Mapping):
        raise OfficialBuildError("SPARQL claim binding requires value.")
    raw_value = _binding_text(binding, "value")
    raw_type = value_binding.get("type")
    value_qid = None
    if raw_type == "uri" and (match := _ENTITY_URI.fullmatch(raw_value)) is not None:
        value_type = "wikidata_entity"
        value_qid = match.group(1)
        value = value_qid
    elif raw_type == "uri":
        value_type = "url"
        value = raw_value
    elif raw_type in {"literal", "typed-literal"}:
        datatype = str(value_binding.get("datatype") or "")
        if datatype.endswith(("#date", "#dateTime")):
            value_type = "time"
        elif datatype.endswith(("#decimal", "#double", "#float", "#integer")):
            value_type = "quantity"
        else:
            value_type = "string"
        value = raw_value
    else:
        raise OfficialBuildError(f"unsupported SPARQL value type: {raw_type}")
    label = _binding_text(binding, "valueLabel")
    if value_qid is not None and (
        label == value_qid or _ENTITY_URI.fullmatch(label) is not None
    ):
        raise OfficialBuildError(
            "Wikidata entity claims require a resolved English value label."
        )
    property_label = _binding_text(binding, "propertyLabel")
    rank_uri = _binding_text(binding, "rank")
    rank = _RANKS.get(rank_uri.rsplit("#", 1)[-1])
    if rank is None:
        raise OfficialBuildError(f"unsupported Wikidata statement rank: {rank_uri}")
    return NormalizedClaim(
        subject_qid=entity_qid,
        property_id=property_id,
        property_label=property_label,
        value_type=value_type,
        value_qid=value_qid,
        value=value,
        label=label,
        rank=rank,
    )


@dataclass(frozen=True)
class OfficialPathPolicy:
    one_hop_routes: tuple[tuple[str, ...], ...]
    two_hop_routes: tuple[tuple[str, ...], ...]
    three_hop_routes: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        for field_name, expected in (
            ("one_hop_routes", 1),
            ("two_hop_routes", 2),
            ("three_hop_routes", 3),
        ):
            routes = tuple(tuple(route) for route in getattr(self, field_name))
            if not routes or any(
                len(route) != expected
                or any(_PID.fullmatch(pid) is None for pid in route)
                for route in routes
            ):
                raise ValueError(f"{field_name} must contain {expected}-property routes.")
            object.__setattr__(self, field_name, routes)


DEFAULT_PATH_POLICIES = MappingProxyType(
    {
        "visual_genome": OfficialPathPolicy(
            one_hop_routes=(("P279",),),
            two_hop_routes=(("P279", "P279"),),
            three_hop_routes=(("P279", "P279", "P279"),),
        ),
        "gldv2": OfficialPathPolicy(
            one_hop_routes=(("P131",),),
            two_hop_routes=(("P131", "P17"),),
            three_hop_routes=(("P131", "P131", "P17"),),
        ),
    }
)


def kg_only_vg_root(root: CanonicalVisualRoot) -> CanonicalVisualRoot:
    if not isinstance(root, CanonicalVisualRoot) or root.source_id != "visual_genome":
        raise ValueError("kg_only_vg_root requires a Visual Genome root.")
    return replace(root, scene_graph_path=())


class OfficialSourceAdapter(Protocol):
    def build_candidates(
        self,
        metadata_paths: Mapping[str, Path],
        *,
        image_count: int,
        work_dir: Path,
    ) -> Sequence["OfficialRootCandidate"]:
        """Join annotations and link roots without downloading images."""

    def materialize_candidate(
        self,
        candidate: "OfficialRootCandidate",
        *,
        work_dir: Path,
    ) -> CanonicalVisualRoot:
        """Fetch and verify one knowledge-qualified image candidate."""


class LegacyOfficialSourceAdapter(Protocol):
    def build_roots(
        self,
        metadata_paths: Mapping[str, Path],
        *,
        image_count: int,
        work_dir: Path,
    ) -> Sequence[CanonicalVisualRoot]:
        """Join official evidence and selectively fetch exact linked roots."""


@dataclass(frozen=True)
class OfficialRootCandidate:
    """Linked source annotation that has not downloaded its image yet."""

    source_id: str
    candidate_id: str
    root_entity_id: str
    root_entity_label: str
    scene_graph_path: tuple[SceneGraphEdge, ...]
    source_annotation: Mapping[str, Any]
    payload: Any = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            type(self.source_id) is not str
            or not self.source_id.strip()
            or type(self.candidate_id) is not str
            or not self.candidate_id.strip()
            or type(self.root_entity_id) is not str
            or _QID.fullmatch(self.root_entity_id) is None
            or type(self.root_entity_label) is not str
            or not self.root_entity_label.strip()
        ):
            raise ValueError("official root candidate identity is invalid.")
        scene_graph_path = tuple(self.scene_graph_path)
        if not all(isinstance(edge, SceneGraphEdge) for edge in scene_graph_path):
            raise ValueError("candidate scene_graph_path is invalid.")
        if self.source_id == "gldv2" and scene_graph_path:
            raise ValueError("GLDv2 candidates cannot carry scene graph edges.")
        if not isinstance(self.source_annotation, Mapping):
            raise ValueError("candidate source_annotation must be a mapping.")
        object.__setattr__(self, "source_id", self.source_id.strip())
        object.__setattr__(self, "candidate_id", self.candidate_id.strip())
        object.__setattr__(self, "root_entity_label", self.root_entity_label.strip())
        object.__setattr__(self, "scene_graph_path", scene_graph_path)


@dataclass(frozen=True)
class _CandidatePathSummary:
    candidate_id: str
    total_hops: int
    route_properties: tuple[str, ...]
    terminal_type: str
    terminal_target: str
    terminal_label: str


class _ResolvedSynset:
    def __init__(self, value: str) -> None:
        match = re.fullmatch(r"([0-9]{8})-([nvars])", value)
        if match is None:
            raise OfficialBuildError("resolved WordNet 3.1 ID is invalid.")
        self._offset = int(match.group(1))
        self._pos = match.group(2)

    def offset(self) -> int:
        return self._offset

    def pos(self) -> str:
        return self._pos


class _ResolverWordNetFacade:
    def __init__(self, resolver: NltkWordNet31Resolver) -> None:
        self.resolver = resolver

    def synset(self, name: str) -> _ResolvedSynset:
        try:
            return _ResolvedSynset(self.resolver.synset_id(name))
        except OfficialBuildError as exc:
            raise ValueError(str(exc)) from exc


class VisualGenomeOfficialAdapter:
    """Official VG annotation join + exact WordNet 3.1/P8814 linker."""

    def __init__(
        self,
        *,
        sparql_client: Any,
        synset_resolver: NltkWordNet31Resolver,
        wordnet_entity_resolver: WordNetEntityResolver | None = None,
        image_fetcher: StreamingImageFetcher,
        seed: int,
        candidate_pool_factor: int = 8,
    ) -> None:
        self.sparql_client = sparql_client
        self.synset_resolver = synset_resolver
        self.wordnet_entity_resolver = (
            wordnet_entity_resolver
            if wordnet_entity_resolver is not None
            else BatchWordNetP8814Resolver(
                sparql_client,
                _ResolverWordNetFacade(synset_resolver),
            )
        )
        self.image_fetcher = image_fetcher
        self.seed = seed
        self.candidate_pool_factor = candidate_pool_factor

    def build_roots(
        self,
        metadata_paths: Mapping[str, Path],
        *,
        image_count: int,
        work_dir: Path,
    ) -> Sequence[CanonicalVisualRoot]:
        roots: list[CanonicalVisualRoot] = []
        for candidate in self.build_candidates(
            metadata_paths, image_count=image_count, work_dir=work_dir
        ):
            try:
                roots.append(self.materialize_candidate(candidate, work_dir=work_dir))
            except OfficialBuildError:
                continue
        if len(roots) == image_count:
            return tuple(roots)
        raise OfficialBuildError(
            f"Visual Genome produced {len(roots)} verified linked images; "
            f"required {image_count}."
        )

    def build_candidates(
        self,
        metadata_paths: Mapping[str, Path],
        *,
        image_count: int,
        work_dir: Path,
    ) -> Sequence[OfficialRootCandidate]:
        from .knowledge_reasoning_vqa_visual_genome import (
            iter_json_array,
            join_vg_annotations,
            rank_vg_candidates,
        )
        required = {
            "image_data",
            "objects",
            "relationships",
            "regions",
            "question_answers",
        }
        if set(metadata_paths) != required:
            raise OfficialBuildError("Visual Genome metadata paths are incomplete.")
        pool_size = max(image_count, image_count * self.candidate_pool_factor)
        image_ranks: list[tuple[str, int]] = []
        seen_ids: set[int] = set()
        for raw in iter_json_array(metadata_paths["image_data"]):
            if not isinstance(raw, Mapping):
                continue
            image_id = raw.get("image_id")
            if type(image_id) is not int or image_id <= 0 or image_id in seen_ids:
                continue
            seen_ids.add(image_id)
            rank = hashlib.sha256(
                f"{self.seed}:{image_id}".encode("utf-8")
            ).hexdigest()
            image_ranks.append((rank, image_id))
        retained = {
            image_id for _, image_id in sorted(image_ranks)[:pool_size]
        }
        joined = join_vg_annotations(
            iter_json_array(metadata_paths["image_data"]),
            iter_json_array(metadata_paths["objects"]),
            iter_json_array(metadata_paths["relationships"]),
            iter_json_array(metadata_paths["regions"]),
            iter_json_array(metadata_paths["question_answers"]),
            retained_image_ids=retained,
        )
        ranked = rank_vg_candidates(joined.candidates, self.seed)
        candidates: list[OfficialRootCandidate] = []
        selected_images: set[str] = set()
        links = self.wordnet_entity_resolver.resolve_many(
            tuple(candidate.visual_anchor["synset_name"] for candidate in ranked)
        )
        for candidate in ranked:
            if candidate.image_id in selected_images:
                continue
            link = links.get(candidate.visual_anchor["synset_name"])
            if link is None:
                continue
            if (
                candidate.visual_anchor["synset_name"] in _UNSAFE_VG_SYNSETS
                or not candidate.source_annotation.get("direct_relationships")
                or not candidate.source_annotation.get("regions")
                or not candidate.source_annotation.get("qas")
            ):
                continue
            candidates.append(
                OfficialRootCandidate(
                    source_id="visual_genome",
                    candidate_id=candidate.image_id,
                    root_entity_id=link.wikidata_qid,
                    root_entity_label=candidate.visual_anchor["label"],
                    scene_graph_path=candidate.scene_graph_path,
                    source_annotation=candidate.source_annotation,
                    payload=(candidate, link),
                )
            )
            selected_images.add(candidate.image_id)
            if len(candidates) == image_count:
                return tuple(candidates)
        raise OfficialBuildError(
            f"Visual Genome produced {len(candidates)} linked annotation candidates; "
            f"required {image_count}."
        )

    def materialize_candidate(
        self, candidate: OfficialRootCandidate, *, work_dir: Path
    ) -> CanonicalVisualRoot:
        from .knowledge_reasoning_vqa_visual_genome import (
            VgAnnotationError,
            candidate_to_visual_root,
        )

        if candidate.source_id != "visual_genome":
            raise OfficialBuildError("Visual Genome adapter received a foreign candidate.")
        raw_candidate, link = candidate.payload
        try:
            fetched = self.image_fetcher.fetch(
                raw_candidate.image_id,
                raw_candidate.url,
                Path(work_dir)
                / "images"
                / "visual_genome"
                / f"{raw_candidate.image_id}.jpg",
            )
            return candidate_to_visual_root(
                raw_candidate,
                link,
                synset_id_resolver=self.synset_resolver.synset_id,
                image_path=str(fetched.path),
                image_sha256=fetched.sha256,
                image_attribution={
                    "dataset": "Visual Genome 1.2",
                    "dataset_url": "https://visualgenome.org/",
                    "terms_url": (
                        "https://homes.cs.washington.edu/~ranjay/visualgenome/"
                    ),
                    "source_image_url": raw_candidate.url,
                    "license_scope": (
                        "source-image terms are external; no per-image license asserted"
                    ),
                },
            )
        except (OfficialBuildError, VgAnnotationError, ValueError) as exc:
            raise OfficialBuildError(
                f"Visual Genome image materialization failed for "
                f"{candidate.candidate_id}: {exc}"
            ) from exc


class Gldv2OfficialAdapter:
    """Official clean-metadata join with bounded image fallback per landmark."""

    def __init__(
        self,
        *,
        sparql_client: Any,
        image_fetcher: StreamingImageFetcher,
        seed: int,
        fallback_count: int = 4,
        candidate_pool_factor: int = 2,
        train_shard: Gldv2TrainShard | None = None,
        category_resolver: CommonsCategoryResolver | None = None,
    ) -> None:
        self.sparql_client = sparql_client
        self.image_fetcher = image_fetcher
        self.seed = seed
        self.fallback_count = fallback_count
        self.candidate_pool_factor = candidate_pool_factor
        self.train_shard = train_shard
        self.category_resolver = (
            category_resolver
            if category_resolver is not None
            else BatchCommonsCategoryResolver(sparql_client)
        )

    def build_roots(
        self,
        metadata_paths: Mapping[str, Path],
        *,
        image_count: int,
        work_dir: Path,
    ) -> Sequence[CanonicalVisualRoot]:
        roots: list[CanonicalVisualRoot] = []
        for candidate in self.build_candidates(
            metadata_paths, image_count=image_count, work_dir=work_dir
        ):
            try:
                roots.append(self.materialize_candidate(candidate, work_dir=work_dir))
            except OfficialBuildError:
                continue
        if len(roots) == image_count:
            return tuple(roots)
        raise OfficialBuildError(
            f"GLDv2 produced {len(roots)} verified linked images; "
            f"required {image_count}."
        )

    def build_candidates(
        self,
        metadata_paths: Mapping[str, Path],
        *,
        image_count: int,
        work_dir: Path,
    ) -> Sequence[OfficialRootCandidate]:
        from .knowledge_reasoning_vqa_gldv2 import (
            join_gldv2_metadata,
        )
        required = {
            "train",
            "train_clean",
            "train_attribution",
            "train_label_to_category",
        }
        if set(metadata_paths) != required:
            raise OfficialBuildError("GLDv2 metadata paths are incomplete.")
        clean_subset = _select_gldv2_clean_subset(
            metadata_paths["train_clean"],
            Path(work_dir) / "metadata" / "gldv2" / "selected-train-clean.csv",
            seed=self.seed,
            limit=max(image_count, image_count * self.candidate_pool_factor),
            eligible_image_ids=(
                None
                if self.train_shard is None
                else self.train_shard.eligible_image_ids
            ),
        )
        joined = join_gldv2_metadata(
            clean_subset,
            metadata_paths["train_label_to_category"],
            metadata_paths["train"],
            metadata_paths["train_attribution"],
            seed=self.seed,
            fallback_count=self.fallback_count,
            eligible_image_ids=(
                None
                if self.train_shard is None
                else self.train_shard.eligible_image_ids
            ),
        )
        links_by_category = self.category_resolver.resolve_many(
            [
                candidate.clean.category_url
                for candidate in joined.candidates
                if candidate.clean.category_url is not None
            ]
        )
        candidates: list[OfficialRootCandidate] = []
        for candidate in joined.candidates:
            category_url = candidate.clean.category_url
            if category_url is None:
                continue
            link = links_by_category.get(category_url)
            if link is None:
                continue
            if not any(
                _gldv2_title_supports_category(
                    candidate.clean.category_title,
                    image_record.attribution["title"],
                )
                for image_record in candidate.images
            ):
                continue
            candidates.append(
                OfficialRootCandidate(
                    source_id="gldv2",
                    candidate_id=candidate.clean.landmark_id,
                    root_entity_id=link.wikidata_qid,
                    root_entity_label=candidate.clean.category_title,
                    scene_graph_path=(),
                    source_annotation={},
                    payload=(candidate, link),
                )
            )
            if len(candidates) == image_count:
                return tuple(candidates)
        raise OfficialBuildError(
            f"GLDv2 produced {len(candidates)} linked annotation candidates; "
            f"required {image_count}."
        )

    def materialize_candidate(
        self, candidate: OfficialRootCandidate, *, work_dir: Path
    ) -> CanonicalVisualRoot:
        from .knowledge_reasoning_vqa_gldv2 import (
            Gldv2AnnotationError,
            VerifiedLocalImage,
            build_gldv2_root,
            resolve_image_metadata,
        )

        if candidate.source_id != "gldv2":
            raise OfficialBuildError("GLDv2 adapter received a foreign candidate.")
        raw_candidate, link = candidate.payload
        category_url = raw_candidate.clean.category_url
        for image_record in raw_candidate.images:
            if not _gldv2_title_supports_category(
                raw_candidate.clean.category_title,
                image_record.attribution["title"],
            ):
                continue
            provider = _OfficialGldv2MetadataProvider(image_record)
            try:
                resolved = resolve_image_metadata(
                    provider,
                    image_record.image_id,
                    image_record.original_url,
                    category_url,
                )
                destination = (
                    Path(work_dir)
                    / "images"
                    / "gldv2"
                    / f"{image_record.image_id}.jpg"
                )
                if (
                    self.train_shard is not None
                    and image_record.image_id in self.train_shard.eligible_image_ids
                ):
                    fetched = self.image_fetcher.verify_downloaded(
                        image_record.image_id,
                        resolved.resolved_url,
                        self.train_shard.extract(image_record.image_id, destination),
                    )
                else:
                    fetched = self.image_fetcher.fetch(
                        image_record.image_id,
                        resolved.resolved_url,
                        destination,
                    )
                local = VerifiedLocalImage(
                    image_id=image_record.image_id,
                    path=str(fetched.path),
                    sha256=fetched.sha256,
                    width=fetched.width,
                    height=fetched.height,
                )
                return build_gldv2_root(
                    raw_candidate,
                    image_record,
                    resolved,
                    link,
                    local,
                )
            except (Gldv2AnnotationError, OfficialBuildError, ValueError):
                continue
        raise OfficialBuildError(
            f"GLDv2 image materialization failed for {candidate.candidate_id}."
        )


class _OfficialGldv2MetadataProvider:
    def __init__(self, image_record: Any) -> None:
        self.image_record = image_record

    def resolve(self, image_id: str, original_url: str, category: str) -> Mapping[str, Any]:
        attribution = self.image_record.attribution
        return {
            "resolved_url": original_url,
            "source_url": attribution["source_url"],
            "author": attribution["author"],
            "license": attribution["license"],
            "title": attribution["title"],
        }


def _select_gldv2_clean_subset(
    source: Path,
    destination: Path,
    *,
    seed: int,
    limit: int,
    eligible_image_ids: frozenset[str] | None = None,
) -> Path:
    ranked: list[tuple[str, dict[str, str]]] = []
    with open(source, "r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["landmark_id", "images"]:
            raise OfficialBuildError(
                "GLDv2 train_clean.csv schema must be landmark_id,images."
            )
        for row in reader:
            landmark_id = str(row.get("landmark_id") or "").strip()
            images = str(row.get("images") or "").strip()
            if not landmark_id.isdigit() or not images:
                continue
            if eligible_image_ids is not None and not (
                set(images.split()) & eligible_image_ids
            ):
                continue
            rank = hashlib.sha256(
                f"{seed}:{landmark_id}".encode("utf-8")
            ).hexdigest()
            ranked.append((rank, {"landmark_id": landmark_id, "images": images}))
    selected = [row for _, row in sorted(ranked)[:limit]]
    if not selected:
        raise OfficialBuildError("GLDv2 clean metadata produced no candidates.")
    payload = io.StringIO(newline="")
    writer = csv.DictWriter(payload, fieldnames=["landmark_id", "images"])
    writer.writeheader()
    writer.writerows(selected)
    return _atomic_bytes(destination, payload.getvalue().encode("utf-8"))


OfficialMaterializer = Callable[[str, list[dict[str, Any]], Path], list[dict[str, Any]]]


def _scene_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise OfficialBuildError(f"{field_name} must be text.")
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > 120 or any(
        marker in normalized for marker in "{}\r\n"
    ):
        raise OfficialBuildError(f"{field_name} is not safe for a question.")
    return normalized


def _scene_endpoint_label(
    relationship: Mapping[str, Any], endpoint_name: str, expected_id: str
) -> str:
    endpoint = relationship.get(endpoint_name)
    if not isinstance(endpoint, Mapping) or str(endpoint.get("object_id")) != expected_id:
        raise OfficialBuildError("scene-graph endpoint evidence is inconsistent.")
    name = endpoint.get("name")
    if isinstance(name, str) and name.strip():
        label = _scene_text(name, "scene-graph endpoint name")
    else:
        names = endpoint.get("names")
        labels = (
            [
                _scene_text(value, "scene-graph endpoint name")
                for value in names
                if isinstance(value, str) and value.strip()
            ]
            if isinstance(names, Sequence) and not isinstance(names, (str, bytes))
            else []
        )
        if not labels:
            raise OfficialBuildError(
                "scene-graph referenced endpoint has no safe label."
            )
        label = labels[0]
    if " ".join(label.casefold().split()) in _AMBIGUOUS_VG_SCENE_LABELS:
        raise OfficialBuildError("scene-graph endpoint label is visually ambiguous.")
    return label


def _vg_bbox_visual_anchor(annotation: Mapping[str, Any]) -> str:
    anchor = annotation.get("anchor")
    image = annotation.get("image")
    if not isinstance(anchor, Mapping) or not isinstance(image, Mapping):
        raise OfficialBuildError("VG bounding-box evidence is incomplete.")
    bbox = anchor.get("bbox")
    coordinates = bbox if isinstance(bbox, Mapping) else anchor
    values = {
        key: coordinates.get(key)
        for key in ("x", "y", "w", "h")
    }
    width = image.get("width")
    height = image.get("height")
    if not all(type(value) in (int, float) for value in (*values.values(), width, height)):
        raise OfficialBuildError("VG bounding-box evidence must be numeric.")
    x, y, box_width, box_height = (float(values[key]) for key in ("x", "y", "w", "h"))
    image_width = float(width)
    image_height = float(height)
    if (
        x < 0
        or y < 0
        or box_width <= 0
        or box_height <= 0
        or image_width <= 0
        or image_height <= 0
        or x + box_width > image_width * 1.02
        or y + box_height > image_height * 1.02
    ):
        raise OfficialBuildError("VG bounding-box evidence is out of bounds.")
    area_ratio = box_width * box_height / (image_width * image_height)
    if area_ratio >= 0.75:
        return "the visual area covering most of the image"
    center_x = (x + box_width / 2) / image_width
    center_y = (y + box_height / 2) / image_height
    horizontal = "left" if center_x < 0.38 else "right" if center_x > 0.62 else ""
    vertical = "upper" if center_y < 0.38 else "lower" if center_y > 0.62 else ""
    if horizontal and vertical:
        return f"the visual element in the {vertical} {horizontal} part of the image"
    if horizontal:
        return f"the visual element on the {horizontal} side of the image"
    if vertical:
        return f"the visual element in the {vertical} part of the image"
    return "the visual element near the center of the image"


_VG_PREPOSITIONAL_PREDICATES = frozenset(
    {
        "above",
        "against",
        "alongside",
        "around",
        "at",
        "behind",
        "below",
        "beside",
        "by",
        "in",
        "in front of",
        "inside",
        "near",
        "next to",
        "on",
        "over",
        "under",
        "with",
    }
)
_VG_STATE_RELATIONS = frozenset(
    {"hanging from", "lying on", "sitting on", "standing on"}
)
_VG_ASYMMETRIC_POSITION_RELATIONS = frozenset(
    {"above", "behind", "below", "in front of", "over", "under"}
)
_VG_ACTIVE_RELATIONS = MappingProxyType(
    {
        "carried": ("carrying", "carried by"),
        "carrying": ("carrying", "carried by"),
        "carries": ("carrying", "carried by"),
        "eating": ("eating", "eaten by"),
        "eats": ("eating", "eaten by"),
        "has": ("with", "belonging to"),
        "have": ("with", "belonging to"),
        "held": ("holding", "held by"),
        "holding": ("holding", "held by"),
        "holds": ("holding", "held by"),
        "riding": ("riding", "ridden by"),
        "rides": ("riding", "ridden by"),
        "using": ("using", "used by"),
        "uses": ("using", "used by"),
        "wearing": ("wearing", "worn by"),
        "wears": ("wearing", "worn by"),
    }
)


def _normalize_vg_scene_predicate(value: str) -> str:
    predicate = " ".join(value.casefold().split())
    for copula in ("is ", "are ", "was ", "were "):
        if predicate.startswith(copula):
            predicate = predicate[len(copula) :]
            break
    aliases = {
        "beneath": "under",
        "laying on": "lying on",
    }
    predicate = aliases.get(predicate, predicate)
    if predicate.endswith((" a", " an", " the")) or predicate not in (
        _VG_PREPOSITIONAL_PREDICATES
        | _VG_STATE_RELATIONS
        | _VG_ACTIVE_RELATIONS.keys()
    ):
        raise OfficialBuildError(
            f"scene-graph predicate is unsupported for safe rendering: {value!r}."
        )
    return predicate


def _render_vg_scene_relation(direction: str, predicate: str, label: str) -> str:
    normalized = _normalize_vg_scene_predicate(predicate)
    if direction == "subject_to_object":
        if normalized in _VG_PREPOSITIONAL_PREDICATES:
            return f"the object {normalized} the {label}"
        if normalized in _VG_STATE_RELATIONS:
            return f"the object {normalized} the {label}"
        forward, _ = _VG_ACTIVE_RELATIONS[normalized]
        if forward == "with":
            return f"the object with the {label}"
        return f"the object {forward} the {label}"
    if direction == "object_to_subject":
        if normalized in _VG_ASYMMETRIC_POSITION_RELATIONS:
            raise OfficialBuildError(
                "reverse asymmetric scene relation is unsafe for visual grounding."
            )
        if normalized in {"alongside", "beside", "by", "near", "next to"}:
            return f"the object {normalized} the {label}"
        if normalized == "with":
            return f"the object accompanied by the {label}"
        if normalized in _VG_PREPOSITIONAL_PREDICATES:
            return f"the object with the {label} {normalized} it"
        if normalized in _VG_STATE_RELATIONS:
            return f"the object with the {label} {normalized} it"
        _, reverse = _VG_ACTIVE_RELATIONS[normalized]
        return f"the object {reverse} the {label}"
    raise OfficialBuildError("scene-graph direction is unsupported.")


def _vg_scene_visual_anchor(path: Mapping[str, Any]) -> str:
    scene_path = path.get("scene_graph_path")
    annotation = path.get("annotation_evidence")
    if (
        not isinstance(scene_path, Sequence)
        or isinstance(scene_path, (str, bytes))
        or len(scene_path) != 1
        or not isinstance(scene_path[0], Mapping)
        or not isinstance(annotation, Mapping)
    ):
        raise OfficialBuildError("VG scene-graph path evidence is incomplete.")
    edge = scene_path[0]
    relationship_id = _scene_text(
        edge.get("relationship_id"), "scene-graph relationship_id"
    )
    relationships = annotation.get("direct_relationships")
    if not isinstance(relationships, Sequence) or isinstance(
        relationships, (str, bytes)
    ):
        raise OfficialBuildError("VG direct relationship evidence is missing.")
    matches = [
        relationship
        for relationship in relationships
        if isinstance(relationship, Mapping)
        and str(relationship.get("relationship_id")) == relationship_id
    ]
    if len(matches) != 1:
        raise OfficialBuildError("VG scene relationship must match exactly one annotation.")
    relationship = matches[0]
    predicate = _scene_text(edge.get("predicate"), "scene-graph predicate")
    raw_predicate = relationship.get("predicate")
    if raw_predicate is not None and _scene_text(
        raw_predicate, "annotated scene-graph predicate"
    ).casefold() != predicate.casefold():
        raise OfficialBuildError("scene-graph predicate evidence is inconsistent.")
    direction = relationship.get("direction")
    anchor_id = str(relationship.get("anchor_object_id"))
    referenced_id = str(relationship.get("referenced_object_id"))
    if direction == "subject_to_object":
        if anchor_id != str(edge.get("subject_id")) or referenced_id != str(
            edge.get("object_id")
        ):
            raise OfficialBuildError("scene-graph direction evidence is inconsistent.")
        label = _scene_endpoint_label(relationship, "object", referenced_id)
        return _render_vg_scene_relation(direction, predicate, label)
    if direction == "object_to_subject":
        if anchor_id != str(edge.get("object_id")) or referenced_id != str(
            edge.get("subject_id")
        ):
            raise OfficialBuildError("scene-graph direction evidence is inconsistent.")
        label = _scene_endpoint_label(relationship, "subject", referenced_id)
        return _render_vg_scene_relation(direction, predicate, label)
    raise OfficialBuildError("scene-graph direction is unsupported.")


def materialize_official_paths(
    source_id: str,
    paths: list[dict[str, Any]],
    work_dir: Path,
) -> list[dict[str, Any]]:
    """Render source-neutral visual questions through the generic materializer."""
    from .knowledge_reasoning_vqa_materialization import (
        ReasoningVqaSourceSpec,
        materialize_reasonvqa_source,
    )

    if type(source_id) is not str or not source_id.strip():
        raise ValueError("source_id must be a nonempty string.")
    if not paths:
        return []
    property_ids = sorted(
        {
            triple["property"]["id"]
            for path in paths
            for triple in path.get("path", [])
        }
    )
    natural_templates = {
        "P31": {
            "sub_clause": "the category of {subject}",
            "main": "Which category does {subject} belong to?",
        },
        "P279": {
            "sub_clause": "the broader class containing {subject}",
            "main": "Which broader class contains {subject}?",
        },
        "P17": {
            "sub_clause": "the country containing {subject}",
            "main": "Which country contains {subject}?",
        },
        "P131": {
            "sub_clause": "the administrative area containing {subject}",
            "main": "Which administrative area contains {subject}?",
        },
    }
    question_templates = {
        property_id: natural_templates.get(
            property_id,
            {
                "sub_clause": "the {property_question_label} of {subject}",
                "main": "What is the {property_question_label} of {subject}?",
            },
        )
        for property_id in property_ids
    }
    route_question_templates = (
        {
            "P279 -> P279": [
                "Which higher-level class includes the class containing {subject}?",
                "A class contains {subject}. Which broader class contains that class?",
                "What higher-level class contains the immediate class of {subject}?",
            ]
        }
        if source_id == "visual_genome"
        else {
            "P131": [
                "Which local administrative area contains {subject}?",
                "In which administrative area is {subject} located?",
                "What is the local administrative area of {subject}?",
            ],
            "P131 -> P17": [
                "In which country is the administrative area containing {subject} located?",
                "A local administrative area contains {subject}. Which country contains that area?",
                "Which country contains the local administrative area of {subject}?",
            ],
            "P131 -> P131 -> P17": [
                "A local area containing {subject} belongs to a broader administrative region. Which country contains that region?",
                "In which country is the broader administrative region containing the local area of {subject}?",
                "Which country contains the higher-level administrative region associated with {subject}?",
            ],
        }
    )
    config = {
        "template_version": "reasoningvqa-vg-gldv2-natural-v1",
        "visual_anchor_template": (
            "the object shown in the image"
            if source_id == "visual_genome"
            else "the site represented by the image"
        ),
        "question_templates": question_templates,
        "route_question_templates": route_question_templates,
        "filter_template_usable_paths": False,
        "root_entity_type": "visual entity",
        "root_entity_domain": source_id,
        "category_ids_by_property": {
            property_id: [index + 1]
            for index, property_id in enumerate(property_ids)
        },
        "difficulty_policy": {
            "negative_strategy": "same_route_property",
            "max_taxonomy_distance": None,
            "drop_rows_without_hard_negatives": True,
        },
    }
    result = materialize_reasonvqa_source(
        path_records=paths,
        config=config,
        source=ReasoningVqaSourceSpec(
            source_id=source_id,
            output_split="train",
            image_archive_uri=f"official-selective://{source_id}",
            image_dir=Path(work_dir) / "images" / source_id,
        ),
        recipe="reasoningvqa_vg_gldv2",
        generator_prompt_version="generic-wikidata-path-v1",
        schema_version="reasoningvqa-v1",
        params={
            "filter_versions": ["official-source-evidence-v1"],
            "intended_split": "train",
        },
    )
    return result.rows


@dataclass(frozen=True)
class OfficialBuildDependencies:
    metadata_downloader: MetadataDownloader
    source_adapters: Mapping[
        str, OfficialSourceAdapter | LegacyOfficialSourceAdapter
    ]
    claim_provider: ClaimProvider
    path_policies: Mapping[str, OfficialPathPolicy]
    materializer: OfficialMaterializer
    # VG P8814 roots are sparser than clean GLDv2 landmark roots after route
    # checks, so acquisition uses independent deterministic replacement pools.
    root_candidate_factors: Mapping[str, int | float] = field(
        default_factory=lambda: {"visual_genome": 8, "gldv2": 1.2}
    )

    def __post_init__(self) -> None:
        source_ids = tuple(self.source_adapters)
        if not source_ids or any(
            type(source_id) is not str or not source_id.strip()
            for source_id in source_ids
        ):
            raise ValueError("source_adapters keys must be nonempty source IDs.")
        for adapter in self.source_adapters.values():
            legacy = callable(getattr(adapter, "build_roots", None))
            deferred = callable(getattr(adapter, "build_candidates", None)) and callable(
                getattr(adapter, "materialize_candidate", None)
            )
            if not (legacy or deferred):
                raise TypeError(
                    "source adapters must expose build_roots() or the deferred "
                    "build_candidates()/materialize_candidate() pair."
                )
        if not callable(getattr(self.metadata_downloader, "download", None)):
            raise TypeError("metadata_downloader must expose download().")
        if not callable(getattr(self.claim_provider, "claims", None)):
            raise TypeError("claim_provider must expose claims().")
        if set(self.path_policies) != set(source_ids) or not all(
            isinstance(policy, OfficialPathPolicy)
            for policy in self.path_policies.values()
        ):
            raise TypeError("path_policies must match source_adapters exactly.")
        if not callable(self.materializer):
            raise TypeError("materializer must be callable.")
        if set(self.root_candidate_factors) != set(source_ids):
            raise ValueError("root_candidate_factors must match source_adapters exactly.")
        if any(
            type(factor) not in (int, float)
            or not math.isfinite(factor)
            or factor <= 0
            for factor in self.root_candidate_factors.values()
        ):
            raise TypeError(
                "root_candidate_factors values must be positive finite numbers."
            )
        object.__setattr__(
            self, "source_adapters", MappingProxyType(dict(self.source_adapters))
        )
        object.__setattr__(
            self, "path_policies", MappingProxyType(dict(self.path_policies))
        )
        object.__setattr__(
            self,
            "root_candidate_factors",
            MappingProxyType(dict(self.root_candidate_factors)),
        )


def default_official_build_dependencies(
    config: Mapping[str, Any],
    *,
    wordnet_corpus_root: str | Path | None,
    gldv2_train_shard: str | Path | None = None,
    gldv2_train_shard_md5: str | None = None,
    gldv2_train_shard_sha256: str | None = None,
) -> OfficialBuildDependencies:
    """Create online dependencies; the WordNet 3.1 corpus path is mandatory."""
    if wordnet_corpus_root is None or not str(wordnet_corpus_root).strip():
        raise OfficialBuildError(
            "An explicit WordNet 3.1 corpus root is required "
            "(--wordnet-corpus-root)."
        )
    corpus_root = Path(wordnet_corpus_root).resolve()
    if not corpus_root.is_dir():
        raise OfficialBuildError(f"WordNet 3.1 corpus root does not exist: {corpus_root}")
    try:
        from nltk.corpus.reader import WordNetCorpusReader
    except ImportError as exc:
        raise OfficialBuildError("NLTK is required to read the WordNet 3.1 corpus.") from exc
    from .knowledge_reasoning_vqa_wikidata import RequestsSparqlClient

    wordnet = WordNetCorpusReader(str(corpus_root), None)
    resolver = NltkWordNet31Resolver(wordnet)
    fetch_config = config["fetch"]
    configured_hosts = {
        (urlparse(entry["url"]).hostname or "").lower()
        for source_id in ("visual_genome", "gldv2")
        for entry in config["sources"][source_id]["metadata"].values()
        if isinstance(entry, Mapping) and "url" in entry
    }
    allowed_hosts = configured_hosts | {
        "homes.cs.washington.edu",
        "s3.amazonaws.com",
        "cs.stanford.edu",
        "visualgenome.org",
        "upload.wikimedia.org",
        "commons.wikimedia.org",
    }
    downloader = RequestsStreamingDownloader(
        timeout_seconds=fetch_config["timeout_seconds"],
        retries=fetch_config["retries"],
        allowed_hosts=allowed_hosts,
    )
    image_fetcher = StreamingImageFetcher(
        downloader, fetch_config["image_max_bytes"]
    )
    train_shard = (
        None
        if gldv2_train_shard is None
        else Gldv2TrainShard(
            gldv2_train_shard,
            expected_md5=gldv2_train_shard_md5,
            expected_sha256=gldv2_train_shard_sha256,
            max_member_bytes=fetch_config["image_max_bytes"],
        )
    )
    sparql_client = RequestsSparqlClient(
        endpoint=config["wikidata"]["endpoint"],
        timeout_seconds=fetch_config["timeout_seconds"],
        max_retries=fetch_config["retries"],
        user_agent="AscendDataForge-ReasoningVQA/1.0",
        cache_dir=Path(config["cache_dir"])
        / "sparql"
        / config["wikidata"]["cache_version"],
    )
    claim_provider = CachedSparqlClaimProvider(
        sparql_client,
        Path(config["cache_dir"]) / "claims",
        config["wikidata"]["cache_version"],
    )
    return OfficialBuildDependencies(
        metadata_downloader=downloader,
        source_adapters={
            "visual_genome": VisualGenomeOfficialAdapter(
                sparql_client=sparql_client,
                synset_resolver=resolver,
                image_fetcher=image_fetcher,
                seed=config["seed"],
            ),
            "gldv2": Gldv2OfficialAdapter(
                sparql_client=sparql_client,
                image_fetcher=image_fetcher,
                seed=config["seed"],
                train_shard=train_shard,
            ),
        },
        claim_provider=claim_provider,
        path_policies=DEFAULT_PATH_POLICIES,
        materializer=materialize_official_paths,
    )


def make_official_build_handlers(
    config: Mapping[str, Any], dependencies: OfficialBuildDependencies
) -> dict[str, Callable[[dict[str, Any]], Mapping[str, Any]]]:
    """Create the four production stages before validation/reporting."""
    work_dir = Path(config["work_dir"]).resolve()
    source_ids = tuple(dependencies.source_adapters)
    if any(source_id not in config["sources"] for source_id in source_ids):
        raise OfficialBuildError(
            "every source adapter requires a matching config source entry."
        )

    def prepare(_context: dict[str, Any]) -> Mapping[str, Any]:
        metadata_files: list[dict[str, Any]] = []
        content_paths: dict[str, dict[str, str]] = {
            source_id: {} for source_id in source_ids
        }
        for source_id in source_ids:
            metadata = config["sources"][source_id]["metadata"]
            for name in sorted(metadata):
                entry = metadata[name]
                if not isinstance(entry, Mapping) or "url" not in entry:
                    continue
                url = entry["url"]
                suffix = Path(urlparse(url).path).suffix or ".bin"
                destination = work_dir / "metadata" / source_id / f"{name}{suffix}"
                downloaded = dependencies.metadata_downloader.download(
                    url,
                    destination,
                    max_bytes=config["fetch"]["metadata_max_bytes"],
                    expected_sha256=entry.get("sha256"),
                )
                content = downloaded.path
                if source_id == "visual_genome":
                    content = safe_extract_single_zip_member(
                        downloaded.path,
                        work_dir / "metadata" / source_id / "extracted" / f"{name}.json",
                        max_bytes=config["fetch"]["metadata_max_bytes"],
                    )
                content_paths[source_id][name] = str(content.resolve())
                content_sha256 = _file_hash(content, "sha256")
                metadata_files.append(
                    {
                        "source_id": source_id,
                        "name": name,
                        "url": url,
                        "path": str(downloaded.path),
                        "expected_sha256": entry.get("sha256"),
                        "actual_sha256": downloaded.sha256,
                        "sha256": downloaded.sha256,
                        "size_bytes": downloaded.size_bytes,
                        "content_path": str(content.resolve()),
                        "content_sha256": content_sha256,
                        "content_size_bytes": content.stat().st_size,
                    }
                )
        return {
            "status": "pass",
            "metadata_files": metadata_files,
            "metadata_contents": content_paths,
        }

    def fetch(context: dict[str, Any]) -> Mapping[str, Any]:
        prepared = context["outputs"]["prepare-roots"]
        contents = prepared.get("metadata_contents")
        if not isinstance(contents, Mapping):
            raise OfficialBuildError("prepare-roots did not bind metadata contents.")
        selected_images: dict[str, list[dict[str, Any]]] = {}
        root_artifacts: dict[str, dict[str, Any]] = {}
        for source_id in source_ids:
            paths = {
                name: Path(path)
                for name, path in dict(contents[source_id]).items()
            }
            target_count = config["sources"][source_id]["image_count"]
            candidate_count = math.ceil(
                target_count * dependencies.root_candidate_factors[source_id]
            )
            adapter = dependencies.source_adapters[source_id]
            build_candidates = getattr(adapter, "build_candidates", None)
            materialize_candidate = getattr(adapter, "materialize_candidate", None)
            if callable(build_candidates) and callable(materialize_candidate):
                candidates = tuple(
                    build_candidates(
                        paths,
                        image_count=candidate_count,
                        work_dir=work_dir,
                    )
                )
                if (
                    len(candidates) != candidate_count
                    or any(
                        not isinstance(candidate, OfficialRootCandidate)
                        or candidate.source_id != source_id
                        for candidate in candidates
                    )
                    or len({candidate.candidate_id for candidate in candidates})
                    != len(candidates)
                ):
                    raise OfficialBuildError(
                        f"{source_id} adapter returned invalid deferred candidates."
                    )
                summaries: list[_CandidatePathSummary] = []
                for offset in range(0, len(candidates), 32):
                    summaries.extend(
                        _summarize_candidate_paths(
                            candidates[offset : offset + 32],
                            dependencies.claim_provider,
                            dependencies.path_policies[source_id],
                        )
                    )
                ordered = _order_candidates_for_contract(
                    candidates,
                    summaries,
                    target_count=target_count,
                    hop_minima=config["sources"][source_id]["hop_minima"],
                )
                materialized: list[CanonicalVisualRoot] = []
                for candidate in ordered:
                    try:
                        root = materialize_candidate(candidate, work_dir=work_dir)
                    except OfficialBuildError:
                        continue
                    if (
                        not isinstance(root, CanonicalVisualRoot)
                        or root.source_id != source_id
                    ):
                        raise OfficialBuildError(
                            f"{source_id} adapter materialized an invalid root."
                        )
                    materialized.append(root)
                    if len(materialized) == target_count:
                        break
                roots = tuple(materialized)
            else:
                candidates = tuple(
                    adapter.build_roots(
                        paths,
                        image_count=candidate_count,
                        work_dir=work_dir,
                    )
                )
                _validate_roots(candidates, source_id, candidate_count)
                qualified: list[tuple[int, int, CanonicalVisualRoot]] = []
                for rank, root in enumerate(candidates):
                    expanded = _expand_roots(
                        [root],
                        dependencies.claim_provider,
                        dependencies.path_policies[source_id],
                    )
                    if expanded:
                        hop_coverage = len(
                            {
                                row["hop_components"]["total_hops"]
                                for row in expanded
                            }
                        )
                        qualified.append((-hop_coverage, rank, root))
                roots = tuple(
                    root for _, _, root in sorted(qualified)[:target_count]
                )
            if len(roots) != target_count:
                raise OfficialBuildError(
                    f"{source_id} produced {len(roots)} roots with reusable paths; "
                    f"required {target_count} from {candidate_count} candidates."
                )
            _validate_roots(roots, source_id, target_count)
            root_path = _atomic_jsonl(
                work_dir / "roots" / f"{source_id}.jsonl",
                (_root_to_dict(root) for root in roots),
            )
            root_artifacts[source_id] = _artifact(root_path, len(roots))
            selected_images[source_id] = [
                {
                    "id": root.image_id,
                    "path": root.image_path,
                    "sha256": root.image_sha256,
                    "width": root.image_width,
                    "height": root.image_height,
                }
                for root in roots
            ]
            manifest_rows = [
                {
                    "candidate_rank": rank,
                    "candidate_id": root.image_id,
                    "attempts": [
                        {
                            "url": root.image_url,
                            "status": "success",
                            "failure_reason": None,
                        }
                    ],
                    "selected": {
                        "id": root.image_id,
                        "url": root.image_url,
                        "path": root.image_path,
                        "sha256": root.image_sha256,
                        "width": root.image_width,
                        "height": root.image_height,
                        "attribution_ref": f"root:{source_id}:{root.image_id}",
                    },
                    "attribution_ref": f"root:{source_id}:{root.image_id}",
                }
                for rank, root in enumerate(roots)
            ]
            _atomic_jsonl(
                work_dir / "manifests" / f"{source_id}-selective.jsonl",
                manifest_rows,
            )
        return {
            "status": "pass",
            "selected_images": selected_images,
            "roots": root_artifacts,
        }

    def expand(context: dict[str, Any]) -> Mapping[str, Any]:
        root_entries = context["outputs"]["fetch-images"].get("roots")
        if not isinstance(root_entries, Mapping):
            raise OfficialBuildError("fetch-images did not bind root artifacts.")
        paths_by_source: dict[str, list[dict[str, Any]]] = {}
        for source_index, source_id in enumerate(source_ids):
            roots = [
                _root_from_dict(row)
                for row in _read_jsonl(Path(root_entries[source_id]["path"]))
            ]
            paths = _expand_roots(
                roots,
                dependencies.claim_provider,
                dependencies.path_policies[source_id],
            )
            for index, record in enumerate(paths):
                record["question_id"] = source_index * 10_000_000 + index
                variant_key = json.dumps(
                    [source_id, record["image_id"], record["route_properties"]],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                record["question_variant"] = int(
                    hashlib.sha256(variant_key).hexdigest()[:8], 16
                )
            paths_by_source[source_id] = paths
        path_artifact = _atomic_jsonl(
            work_dir / "inputs" / "expanded-paths.jsonl",
            (
                row
                for source_id in source_ids
                for row in paths_by_source[source_id]
            ),
        )
        return {
            "status": "pass",
            "paths": paths_by_source,
            "path_artifact": _artifact(
                path_artifact, sum(len(rows) for rows in paths_by_source.values())
            ),
        }

    def materialize(context: dict[str, Any]) -> Mapping[str, Any]:
        paths_by_source = context["outputs"]["expand-paths"].get("paths")
        if not isinstance(paths_by_source, Mapping):
            raise OfficialBuildError("expand-paths did not bind source paths.")
        rows_by_source = {
            source_id: dependencies.materializer(
                source_id, list(paths_by_source[source_id]), work_dir
            )
            for source_id in source_ids
        }
        qa_path = _atomic_jsonl(
            work_dir / "inputs" / "materialized-qa.jsonl",
            (
                row
                for source_id in source_ids
                for row in rows_by_source[source_id]
            ),
        )
        return {
            "status": "pass",
            "qa": _artifact(
                qa_path, sum(len(rows) for rows in rows_by_source.values())
            ),
            "qa_rows": rows_by_source,
        }

    return {
        "prepare-roots": prepare,
        "fetch-images": fetch,
        "expand-paths": expand,
        "materialize": materialize,
    }


def _expand_roots(
    roots: Sequence[CanonicalVisualRoot],
    claim_provider: ClaimProvider,
    policy: OfficialPathPolicy,
) -> list[dict[str, Any]]:
    jobs: list[tuple[CanonicalVisualRoot, int, WikidataExpansionPolicy]] = []
    route_sets = {
        1: policy.one_hop_routes,
        2: policy.two_hop_routes,
        3: policy.three_hop_routes,
    }
    for root in roots:
        for target_hop in (1, 2, 3):
            if root.source_id == "visual_genome" and target_hop == 1:
                variant = kg_only_vg_root(root)
                knowledge_hops = 1
            else:
                variant = root
                knowledge_hops = target_hop - len(variant.scene_graph_path)
            if knowledge_hops not in route_sets:
                continue
            expansion_policy = WikidataExpansionPolicy(
                allowed_routes=route_sets[knowledge_hops],
                max_knowledge_hops=knowledge_hops,
                terminal_value_types=_TERMINAL_TYPES,
            )
            jobs.append((variant, target_hop, expansion_policy))

    _prefetch_expansion_jobs(jobs, claim_provider)
    results: list[dict[str, Any]] = []
    for variant, target_hop, expansion_policy in jobs:
        paths = expand_wikidata_paths(
            variant.root_entity_id, expansion_policy, claim_provider
        )
        if not paths:
            continue
        if _path_has_same_label(variant.root_entity_label, paths[0]):
            continue
        record = claims_to_path_record(variant, paths[0])
        if record["hop_components"]["total_hops"] != target_hop:
            raise OfficialBuildError("expanded path violated the requested hop count.")
        if (
            variant.source_id == "visual_genome"
            and _low_information_vg_answer(record["final_answer"]["label"])
        ):
            continue
        if record["scene_graph_path"]:
            try:
                record["visual_anchor_template"] = _vg_scene_visual_anchor(record)
            except OfficialBuildError:
                continue
        elif variant.source_id == "visual_genome":
            try:
                record["visual_anchor_template"] = _vg_bbox_visual_anchor(
                    record["annotation_evidence"]
                )
            except OfficialBuildError:
                pass
        results.append(record)
    return results


def _summarize_candidate_paths(
    candidates: Sequence[OfficialRootCandidate],
    claim_provider: ClaimProvider,
    policy: OfficialPathPolicy,
) -> list[_CandidatePathSummary]:
    jobs: list[
        tuple[OfficialRootCandidate, int, WikidataExpansionPolicy]
    ] = []
    route_sets = {
        1: policy.one_hop_routes,
        2: policy.two_hop_routes,
        3: policy.three_hop_routes,
    }
    for candidate in candidates:
        for target_hop in (1, 2, 3):
            scene_hops = (
                0
                if candidate.source_id == "visual_genome" and target_hop == 1
                else len(candidate.scene_graph_path)
            )
            knowledge_hops = target_hop - scene_hops
            if knowledge_hops not in route_sets:
                continue
            jobs.append(
                (
                    candidate,
                    target_hop,
                    WikidataExpansionPolicy(
                        allowed_routes=route_sets[knowledge_hops],
                        max_knowledge_hops=knowledge_hops,
                        terminal_value_types=_TERMINAL_TYPES,
                    ),
                )
            )
    _prefetch_path_policies(
        [(candidate.root_entity_id, expansion_policy) for candidate, _, expansion_policy in jobs],
        claim_provider,
    )
    summaries: list[_CandidatePathSummary] = []
    for candidate, target_hop, expansion_policy in jobs:
        paths = expand_wikidata_paths(
            candidate.root_entity_id, expansion_policy, claim_provider
        )
        if not paths:
            continue
        if _path_has_same_label(candidate.root_entity_label, paths[0]):
            continue
        terminal = paths[0][-1]
        if (
            candidate.source_id == "visual_genome"
            and _low_information_vg_answer(terminal.label)
        ):
            continue
        if target_hop > len(paths[0]) and candidate.scene_graph_path:
            try:
                _vg_scene_visual_anchor(
                    {
                        "scene_graph_path": [
                            asdict(edge) for edge in candidate.scene_graph_path
                        ],
                        "annotation_evidence": candidate.source_annotation,
                    }
                )
            except OfficialBuildError:
                continue
        elif candidate.source_id == "visual_genome" and target_hop == 1:
            try:
                _vg_bbox_visual_anchor(candidate.source_annotation)
            except OfficialBuildError:
                pass
        summaries.append(
            _CandidatePathSummary(
                candidate_id=candidate.candidate_id,
                total_hops=target_hop,
                route_properties=tuple(claim.property_id for claim in paths[0]),
                terminal_type=terminal.value_type,
                terminal_target=terminal.value_qid or terminal.value,
                terminal_label=" ".join(terminal.label.casefold().split()),
            )
        )
    return summaries


def _order_candidates_for_contract(
    candidates: Sequence[OfficialRootCandidate],
    summaries: Sequence[_CandidatePathSummary],
    *,
    target_count: int,
    hop_minima: Mapping[int, int],
) -> tuple[OfficialRootCandidate, ...]:
    rank = {candidate.candidate_id: index for index, candidate in enumerate(candidates)}
    by_candidate: dict[str, list[_CandidatePathSummary]] = {}
    for summary in summaries:
        by_candidate.setdefault(summary.candidate_id, []).append(summary)
    qualified = [
        candidate for candidate in candidates if candidate.candidate_id in by_candidate
    ]
    base_order = sorted(
        qualified,
        key=lambda candidate: (
            -len({item.total_hops for item in by_candidate[candidate.candidate_id]}),
            rank[candidate.candidate_id],
        ),
    )
    priority_ids: list[str] = []
    priority_set: set[str] = set()

    def prioritize(candidate_id: str) -> None:
        if candidate_id not in priority_set:
            priority_ids.append(candidate_id)
            priority_set.add(candidate_id)

    for hop in (3, 2, 1):
        minimum = hop_minima.get(hop, 0)
        if minimum <= 0:
            continue
        groups: dict[tuple[tuple[str, ...], str], list[_CandidatePathSummary]] = {}
        for summary in summaries:
            if summary.total_hops == hop:
                groups.setdefault(
                    (summary.route_properties, summary.terminal_type), []
                ).append(summary)
        viable: list[
            tuple[
                int,
                int,
                tuple[str, ...],
                str,
                list[_CandidatePathSummary],
                list[_CandidatePathSummary],
            ]
        ] = []
        for (route, terminal_type), group in groups.items():
            ordered_group = sorted(group, key=lambda item: rank[item.candidate_id])
            distinct: list[_CandidatePathSummary] = []
            seen_targets: set[str] = set()
            seen_labels: set[str] = set()
            for summary in ordered_group:
                if (
                    summary.terminal_target in seen_targets
                    or summary.terminal_label in seen_labels
                ):
                    continue
                distinct.append(summary)
                seen_targets.add(summary.terminal_target)
                seen_labels.add(summary.terminal_label)
            support_count = len({item.candidate_id for item in ordered_group})
            if support_count >= minimum and len(distinct) >= 4:
                viable.append(
                    (
                        -support_count,
                        -len(distinct),
                        route,
                        terminal_type,
                        ordered_group,
                        distinct,
                    )
                )
        if not viable:
            raise OfficialBuildError(
                f"no {hop}-hop route has both {minimum} candidate roots and "
                "four distinct hard-negative terminals."
            )
        _, _, _, _, chosen, distinct = sorted(viable, key=lambda item: item[:4])[0]
        for summary in distinct[: min(8, target_count)]:
            prioritize(summary.candidate_id)
        supported_ids: list[str] = []
        for summary in chosen:
            if summary.candidate_id not in supported_ids:
                supported_ids.append(summary.candidate_id)
        for candidate_id in supported_ids[:minimum]:
            prioritize(candidate_id)

    if len(priority_ids) > target_count:
        raise OfficialBuildError(
            "hop minima require more distinct candidate roots than the image quota."
        )
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    return tuple(
        [by_id[candidate_id] for candidate_id in priority_ids]
        + [
            candidate
            for candidate in base_order
            if candidate.candidate_id not in priority_set
        ]
    )


def _prefetch_expansion_jobs(
    jobs: Sequence[tuple[CanonicalVisualRoot, int, WikidataExpansionPolicy]],
    claim_provider: ClaimProvider,
) -> None:
    _prefetch_path_policies(
        [(root.root_entity_id, policy) for root, _, policy in jobs],
        claim_provider,
    )


def _prefetch_path_policies(
    jobs: Sequence[tuple[str, WikidataExpansionPolicy]],
    claim_provider: ClaimProvider,
) -> None:
    prefetch = getattr(claim_provider, "prefetch", None)
    if not callable(prefetch):
        return
    states = {
        (root_entity_id, route, 0, frozenset({root_entity_id}))
        for root_entity_id, policy in jobs
        for route in policy.allowed_routes
    }
    while states:
        pairs = tuple(
            sorted(
                {
                    (entity_qid, route[index])
                    for entity_qid, route, index, _ in states
                }
            )
        )
        prefetch(pairs)
        next_states: set[
            tuple[str, tuple[str, ...], int, frozenset[str]]
        ] = set()
        for entity_qid, route, index, visited_qids in states:
            if index == len(route) - 1:
                continue
            for claim in claim_provider.claims(entity_qid, route[index]):
                if (
                    not isinstance(claim, NormalizedClaim)
                    or claim.subject_qid != entity_qid
                    or claim.property_id != route[index]
                    or claim.rank == "deprecated"
                    or claim.value_qid is None
                    or claim.value_qid in visited_qids
                ):
                    continue
                next_states.add(
                    (
                        claim.value_qid,
                        route,
                        index + 1,
                        visited_qids | {claim.value_qid},
                    )
                )
        states = next_states


def _validate_roots(
    roots: Sequence[CanonicalVisualRoot], source_id: str, expected: int
) -> None:
    if len(roots) != expected:
        raise OfficialBuildError(
            f"{source_id} requires exactly {expected} roots; got {len(roots)}."
        )
    identities = set()
    for root in roots:
        if not isinstance(root, CanonicalVisualRoot) or root.source_id != source_id:
            raise OfficialBuildError(f"{source_id} adapter returned an invalid root.")
        if root.image_id in identities:
            raise OfficialBuildError(f"{source_id} adapter returned duplicate images.")
        identities.add(root.image_id)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _root_to_dict(root: CanonicalVisualRoot) -> dict[str, Any]:
    return {
        "source_id": root.source_id,
        "image_id": root.image_id,
        "image_url": root.image_url,
        "image_path": root.image_path,
        "image_sha256": root.image_sha256,
        "image_width": root.image_width,
        "image_height": root.image_height,
        "image_attribution": _plain(root.image_attribution),
        "visual_anchor": _plain(root.visual_anchor),
        "scene_graph_path": [asdict(edge) for edge in root.scene_graph_path],
        "root_entity_id": root.root_entity_id,
        "root_entity_label": root.root_entity_label,
        "linking_evidence": asdict(root.linking_evidence),
        "source_annotation": _plain(root.source_annotation),
    }


def _root_from_dict(value: Mapping[str, Any]) -> CanonicalVisualRoot:
    return CanonicalVisualRoot(
        source_id=value["source_id"],
        image_id=value["image_id"],
        image_url=value["image_url"],
        image_path=value["image_path"],
        image_sha256=value["image_sha256"],
        image_width=value["image_width"],
        image_height=value["image_height"],
        image_attribution=value["image_attribution"],
        visual_anchor=value["visual_anchor"],
        scene_graph_path=tuple(
            SceneGraphEdge(**edge) for edge in value["scene_graph_path"]
        ),
        root_entity_id=value["root_entity_id"],
        root_entity_label=value["root_entity_label"],
        linking_evidence=EntityLinkEvidence(**value["linking_evidence"]),
        source_annotation=value["source_annotation"],
    )


def _atomic_json(path: Path, value: Any) -> Path:
    payload = json.dumps(
        _plain(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return _atomic_bytes(path, payload)


def _file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_jsonl(path: Path, rows: Any) -> Path:
    payload = b"".join(
        json.dumps(
            _plain(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
        for row in rows
    )
    return _atomic_bytes(path, payload)


def _atomic_bytes(path: Path, payload: bytes) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _artifact(path: Path, row_count: int) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": row_count,
    }


__all__ = [
    "CachedSparqlClaimProvider",
    "DEFAULT_PATH_POLICIES",
    "DownloadedMetadata",
    "FetchedImage",
    "Gldv2OfficialAdapter",
    "Gldv2TrainShard",
    "LegacyOfficialSourceAdapter",
    "MetadataDownloader",
    "NltkWordNet31Resolver",
    "OfficialBuildDependencies",
    "OfficialBuildError",
    "OfficialPathPolicy",
    "OfficialRootCandidate",
    "OfficialSourceAdapter",
    "RequestsStreamingDownloader",
    "StreamingImageFetcher",
    "VisualGenomeOfficialAdapter",
    "default_official_build_dependencies",
    "kg_only_vg_root",
    "make_official_build_handlers",
    "materialize_official_paths",
    "safe_extract_single_zip_member",
]

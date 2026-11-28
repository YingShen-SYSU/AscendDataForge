from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Protocol
from urllib.parse import quote, unquote, urlparse

import requests

from .knowledge_reasoning_vqa_sources import (
    CanonicalVisualRoot,
    EntityLinkEvidence,
    hop_components,
)


_QID = re.compile(r"Q[0-9]+")
_PID = re.compile(r"P[0-9]+")
_ENTITY_URI = re.compile(
    r"https?://(?:www\.)?wikidata\.org/entity/(Q[0-9]+)"
)
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_ALLOWED_RANKS = frozenset({"normal", "preferred", "deprecated"})
_ENTITY_VALUE_TYPES = frozenset({"wikidata_entity", "wikibase-item"})
_LITERAL_VALUE_TYPES = frozenset(
    {"literal", "string", "quantity", "time", "url", "external_id"}
)
_ALLOWED_VALUE_TYPES = _ENTITY_VALUE_TYPES | _LITERAL_VALUE_TYPES
_UNKNOWN_SENTINELS = frozenset(
    {"unknown", "unknown value", "somevalue", "novalue", "no value", "n/a", "none", "null", "-"}
)
_COMMONS_HOSTS = frozenset({"commons.wikimedia.org", "www.commons.wikimedia.org"})


class EntityLinkError(ValueError):
    """Raised when exact source evidence does not identify one Wikidata item."""


class WikidataQueryError(RuntimeError):
    """Raised when a SPARQL request or its cached result is invalid."""


class SparqlClient(Protocol):
    def query(self, query: str) -> list[Mapping[str, Any]]:
        """Return SPARQL result bindings."""


class CommonsCategoryResolver(Protocol):
    def resolve_many(
        self, values: Sequence[str]
    ) -> Mapping[str, EntityLinkEvidence]:
        """Return only categories that resolve to exactly one Wikidata item."""


class WordNetEntityResolver(Protocol):
    def resolve_many(
        self, values: Sequence[str]
    ) -> Mapping[str, EntityLinkEvidence]:
        """Return only synsets that resolve to exactly one Wikidata item."""


class ClaimProvider(Protocol):
    def claims(
        self,
        entity_qid: str,
        property_id: str,
    ) -> Sequence[NormalizedClaim]:
        """Return normalized claims for an entity-property pair."""


class RequestsSparqlClient:
    def __init__(
        self,
        endpoint: str,
        timeout_seconds: float,
        max_retries: int,
        user_agent: str,
        cache_dir: str | Path | None = None,
        *,
        session: Any | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("endpoint must be an absolute http or https URL.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be greater than zero.")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a nonnegative integer.")
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ValueError("user_agent must be a nonempty string.")

        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.user_agent = user_agent.strip()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = session if session is not None else requests.Session()
        self._sleeper = sleeper

    def query(self, query: str) -> list[Mapping[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string.")
        cache_path = self._cache_path(query)
        if cache_path is not None and cache_path.exists():
            return self._read_cache(cache_path)

        bindings = self._request(query)
        if cache_path is not None:
            self._write_cache(cache_path, bindings)
        return bindings

    def _cache_path(self, query: str) -> Path | None:
        if self.cache_dir is None:
            return None
        identity = json.dumps(
            [self.endpoint, query],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> list[Mapping[str, Any]]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise WikidataQueryError(f"Invalid SPARQL cache file {path}: {exc}") from exc
        return _validate_bindings(payload, context="cache schema")

    def _write_cache(
        self,
        path: Path,
        bindings: list[Mapping[str, Any]],
    ) -> None:
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_name = handle.name
                json.dump(bindings, handle, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except (OSError, TypeError, ValueError) as exc:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink(missing_ok=True)
                except OSError:
                    pass
            raise WikidataQueryError(f"Could not write SPARQL cache {path}: {exc}") from exc

    def _request(self, query: str) -> list[Mapping[str, Any]]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.get(
                    self.endpoint,
                    params={"query": query, "format": "json"},
                    timeout=self.timeout_seconds,
                    headers={"User-Agent": self.user_agent},
                )
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    self._sleeper(0.1 * (2**attempt))
                    continue
                raise WikidataQueryError(
                    f"SPARQL transport failed after {attempt + 1} attempt(s): {exc}"
                ) from exc

            status_code = getattr(response, "status_code", None)
            if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._sleeper(0.1 * (2**attempt))
                continue
            if not isinstance(status_code, int) or not 200 <= status_code < 300:
                raise WikidataQueryError(f"SPARQL HTTP status {status_code}.")
            try:
                payload = response.json()
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise WikidataQueryError(f"SPARQL response is not valid JSON: {exc}") from exc
            if not isinstance(payload, Mapping):
                raise WikidataQueryError("SPARQL response schema must be an object.")
            results = payload.get("results")
            if not isinstance(results, Mapping) or "bindings" not in results:
                raise WikidataQueryError(
                    "SPARQL response schema requires results.bindings."
                )
            return _validate_bindings(
                results["bindings"],
                context="SPARQL response schema",
            )
        raise AssertionError("bounded request loop exhausted unexpectedly")


def _validate_bindings(value: Any, *, context: str) -> list[Mapping[str, Any]]:
    if not isinstance(value, list) or not all(
        isinstance(binding, Mapping) for binding in value
    ):
        raise WikidataQueryError(f"{context} requires a list of binding objects.")
    return [dict(binding) for binding in value]


def _nonempty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string.")
    return value.strip()


def _english_language(value: Any, field_name: str) -> str:
    language = _nonempty_string(value, field_name).lower()
    if language != "en":
        raise ValueError(f"{field_name} must be 'en'.")
    return language


def _human_label(value: Any, field_name: str, identifier: str | None = None) -> str:
    label = _nonempty_string(value, field_name)
    if label.casefold() in _UNKNOWN_SENTINELS:
        raise ValueError(f"{field_name} cannot be an unknown-value sentinel.")
    if identifier is not None and label == identifier:
        raise ValueError(f"{field_name} cannot equal identifier {identifier}.")
    return label


def _is_strict_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    )


def _qid(value: Any, field_name: str) -> str:
    normalized = _nonempty_string(value, field_name)
    if _QID.fullmatch(normalized) is None:
        raise ValueError(f"{field_name} must match Q followed by digits.")
    return normalized


def _pid(value: Any, field_name: str) -> str:
    normalized = _nonempty_string(value, field_name)
    if _PID.fullmatch(normalized) is None:
        raise ValueError(f"{field_name} property must match P followed by digits.")
    return normalized


def _sparql_literal(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _unique_qid(bindings: list[Mapping[str, Any]], source: str) -> str:
    qids: set[str] = set()
    for binding in bindings:
        item = binding.get("item")
        if not isinstance(item, Mapping) or item.get("type") != "uri":
            raise EntityLinkError(f"{source} returned an invalid item URI binding.")
        uri = item.get("value")
        if not isinstance(uri, str):
            raise EntityLinkError(f"{source} returned an invalid item URI binding.")
        match = _ENTITY_URI.fullmatch(uri)
        if match is None:
            raise EntityLinkError(f"{source} returned a non-Wikidata item URI: {uri}")
        qids.add(match.group(1))
    if len(qids) != 1:
        raise EntityLinkError(
            f"{source} must resolve to exactly one Wikidata QID; got {len(qids)}."
        )
    return next(iter(qids))


def wordnet_synset_id(synset: Any) -> str:
    try:
        offset = synset.offset()
        pos = synset.pos()
    except (AttributeError, TypeError) as exc:
        raise ValueError("synset must expose callable offset() and pos().") from exc
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("WordNet synset offset must be a nonnegative integer.")
    if offset > 99_999_999:
        raise ValueError("WordNet synset offset must fit in eight digits.")
    if not isinstance(pos, str) or pos not in {"n", "v", "a", "r", "s"}:
        raise ValueError("WordNet synset POS must be one of n, v, a, r, or s.")
    return f"{offset:08d}-{pos}"


def link_wordnet_synset(
    synset_name: str,
    wordnet: Any,
    client: SparqlClient,
) -> EntityLinkEvidence:
    source_value = _nonempty_string(synset_name, "synset_name")
    try:
        synset = wordnet.synset(source_value)
    except LookupError as exc:
        raise EntityLinkError(
            "NLTK WordNet corpus is missing; install it outside this runtime. "
            "Runtime download is intentionally disabled."
        ) from exc
    except (AttributeError, TypeError) as exc:
        raise EntityLinkError("wordnet must expose synset(name).") from exc
    normalized_value = wordnet_synset_id(synset)
    literal = _sparql_literal(normalized_value)
    query = f"""
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
SELECT DISTINCT ?item WHERE {{
  VALUES ?wordnetId {{ {literal} }}
  ?item wdt:P8814 ?wordnetId .
}}
""".strip()
    qid = _unique_qid(client.query(query), "WordNet P8814 link")
    return EntityLinkEvidence(
        method="wordnet_p8814",
        source_value=source_value,
        normalized_value=normalized_value,
        wikidata_qid=qid,
    )


def link_wordnet_synsets(
    synset_names: Sequence[str],
    wordnet: Any,
    client: SparqlClient,
    *,
    batch_size: int = 64,
) -> dict[str, EntityLinkEvidence]:
    """Resolve exact WordNet offsets through P8814 in deterministic batches.

    Synsets that are absent from WordNet/P8814 or map to multiple Wikidata
    items are omitted. Malformed or unrequested endpoint bindings are rejected.
    """
    if isinstance(synset_names, (str, bytes)):
        raise TypeError("synset_names must be a sequence of WordNet synset names.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    synset = getattr(wordnet, "synset", None)
    if not callable(synset):
        raise EntityLinkError("wordnet must expose synset(name).")

    sources_by_id: dict[str, list[str]] = {}
    seen_source_values: set[str] = set()
    for value in synset_names:
        source_value = _nonempty_string(value, "synset_name")
        if source_value in seen_source_values:
            continue
        seen_source_values.add(source_value)
        try:
            normalized_value = wordnet_synset_id(synset(source_value))
        except (LookupError, ValueError):
            continue
        except (AttributeError, TypeError) as exc:
            raise EntityLinkError("wordnet must expose synset(name).") from exc
        sources_by_id.setdefault(normalized_value, []).append(source_value)

    qids_by_id: dict[str, set[str]] = {
        normalized_value: set() for normalized_value in sources_by_id
    }
    normalized_values = sorted(sources_by_id)
    for offset in range(0, len(normalized_values), batch_size):
        chunk = normalized_values[offset : offset + batch_size]
        literals = " ".join(_sparql_literal(value) for value in chunk)
        query = f"""
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
SELECT DISTINCT ?wordnetId ?item WHERE {{
  VALUES ?wordnetId {{ {literals} }}
  ?item wdt:P8814 ?wordnetId .
}}
""".strip()
        for binding in client.query(query):
            id_binding = binding.get("wordnetId")
            if (
                not isinstance(id_binding, Mapping)
                or id_binding.get("type") != "literal"
                or not isinstance(id_binding.get("value"), str)
            ):
                raise EntityLinkError(
                    "WordNet P8814 batch link returned an invalid ID binding."
                )
            returned_id = id_binding["value"]
            if returned_id not in qids_by_id or returned_id not in chunk:
                raise EntityLinkError(
                    "WordNet P8814 batch link returned an unrequested ID."
                )
            qids_by_id[returned_id].add(
                _unique_qid([binding], "WordNet P8814 batch link")
            )

    linked: dict[str, EntityLinkEvidence] = {}
    for normalized_value in normalized_values:
        qids = qids_by_id[normalized_value]
        if len(qids) != 1:
            continue
        qid = next(iter(qids))
        for source_value in sources_by_id[normalized_value]:
            linked[source_value] = EntityLinkEvidence(
                method="wordnet_p8814",
                source_value=source_value,
                normalized_value=normalized_value,
                wikidata_qid=qid,
            )
    return linked


class BatchWordNetP8814Resolver:
    """Injectable exact resolver backed by cached SPARQL batch queries."""

    def __init__(
        self,
        client: SparqlClient,
        wordnet: Any,
        *,
        batch_size: int = 64,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self.client = client
        self.wordnet = wordnet
        self.batch_size = batch_size

    def resolve_many(
        self, values: Sequence[str]
    ) -> Mapping[str, EntityLinkEvidence]:
        return link_wordnet_synsets(
            values,
            self.wordnet,
            self.client,
            batch_size=self.batch_size,
        )


def normalize_commons_category(url_or_title: str) -> str:
    value = _nonempty_string(url_or_title, "url_or_title")
    if "://" in value or value.startswith("//"):
        parsed = urlparse(value)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.netloc.lower() not in _COMMONS_HOSTS
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Commons category URL must use the canonical Commons host "
                "without query or fragment."
            )
        decoded_path = unquote(parsed.path)
        match = re.fullmatch(r"/wiki/Category:(.+)", decoded_path)
        if match is None:
            raise ValueError(
                "Commons category URL path must be exactly /wiki/Category:<title>."
            )
        value = match.group(1)
    else:
        value = unquote(value).strip()
        if value.lower().startswith("category:"):
            value = value[len("Category:") :]
    value = value.replace("_", " ")
    value = " ".join(value.split())
    if not value:
        raise ValueError("Commons category title must be nonempty.")
    return value


def link_commons_category(
    value: str,
    client: SparqlClient,
) -> EntityLinkEvidence:
    source_value = _nonempty_string(value, "value")
    title = normalize_commons_category(source_value)
    literal = _sparql_literal(title)
    category_url = "https://commons.wikimedia.org/wiki/Category:" + quote(
        title.replace(" ", "_"),
        safe="_()!$&'*,;=:@-.",
    )
    query = f"""
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX schema: <http://schema.org/>
SELECT DISTINCT ?item WHERE {{
  {{ ?item wdt:P373 {literal} . }}
  UNION
  {{ <{category_url}> schema:about ?item ;
       schema:isPartOf <https://commons.wikimedia.org/> . }}
}}
""".strip()
    qid = _unique_qid(client.query(query), "Commons category link")
    return EntityLinkEvidence(
        method="commons_p373_or_sitelink",
        source_value=source_value,
        normalized_value=title,
        wikidata_qid=qid,
    )


def link_commons_categories(
    values: Sequence[str],
    client: SparqlClient,
    *,
    batch_size: int = 32,
) -> dict[str, EntityLinkEvidence]:
    """Resolve Commons categories in exact, deterministic SPARQL batches.

    Categories with zero or multiple QIDs are deliberately omitted. Invalid
    source values or malformed endpoint bindings still fail the whole call.
    """
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be a sequence of Commons categories.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    sources_by_title: dict[str, list[str]] = {}
    for value in values:
        source_value = _nonempty_string(value, "value")
        title = normalize_commons_category(source_value)
        sources_by_title.setdefault(title, []).append(source_value)

    qids_by_title: dict[str, set[str]] = {
        title: set() for title in sources_by_title
    }
    titles = sorted(sources_by_title)

    def query_chunk(chunk: list[str]) -> list[Mapping[str, Any]]:
        title_values = "\n".join(_sparql_literal(title) for title in chunk)
        value_rows = []
        for title in chunk:
            category_url = "https://commons.wikimedia.org/wiki/Category:" + quote(
                title.replace(" ", "_"),
                safe="_()!$&'*,;=:@-.",
            )
            value_rows.append(f"({_sparql_literal(title)} <{category_url}>)")
        p373_query = f"""
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
SELECT DISTINCT ?title ?item WHERE {{
  VALUES ?title {{
    {title_values}
  }}
  ?item wdt:P373 ?title .
}}
""".strip()
        sitelink_query = f"""
PREFIX schema: <http://schema.org/>
SELECT DISTINCT ?title ?item WHERE {{
  VALUES (?title ?categoryUrl) {{
    {chr(10).join(value_rows)}
  }}
  ?categoryUrl schema:about ?item ;
               schema:isPartOf <https://commons.wikimedia.org/> .
}}
""".strip()
        try:
            return list(client.query(p373_query)) + list(client.query(sitelink_query))
        except WikidataQueryError:
            if len(chunk) == 1:
                title = chunk[0]
                category_url = (
                    "https://commons.wikimedia.org/wiki/Category:"
                    + quote(
                        title.replace(" ", "_"),
                        safe="_()!$&'*,;=:@-.",
                    )
                )
                direct_query = f"""
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX schema: <http://schema.org/>
SELECT DISTINCT ?item WHERE {{
  {{ ?item wdt:P373 {_sparql_literal(title)} . }}
  UNION
  {{ <{category_url}> schema:about ?item ;
       schema:isPartOf <https://commons.wikimedia.org/> . }}
}}
""".strip()
                return [
                    {
                        **binding,
                        "title": {"type": "literal", "value": title},
                    }
                    for binding in client.query(direct_query)
                ]
            midpoint = len(chunk) // 2
            return query_chunk(chunk[:midpoint]) + query_chunk(chunk[midpoint:])

    for offset in range(0, len(titles), batch_size):
        chunk = titles[offset : offset + batch_size]
        for binding in query_chunk(chunk):
            title_binding = binding.get("title")
            if (
                not isinstance(title_binding, Mapping)
                or title_binding.get("type") != "literal"
                or not isinstance(title_binding.get("value"), str)
            ):
                raise EntityLinkError(
                    "Commons category batch link returned an invalid title binding."
                )
            returned_title = title_binding["value"]
            if returned_title not in qids_by_title or returned_title not in chunk:
                raise EntityLinkError(
                    "Commons category batch link returned an unrequested title."
                )
            qids_by_title[returned_title].add(
                _unique_qid([binding], "Commons category batch link")
            )

    linked: dict[str, EntityLinkEvidence] = {}
    for title in titles:
        qids = qids_by_title[title]
        if len(qids) != 1:
            continue
        qid = next(iter(qids))
        for source_value in sources_by_title[title]:
            linked[source_value] = EntityLinkEvidence(
                method="commons_p373_or_sitelink",
                source_value=source_value,
                normalized_value=title,
                wikidata_qid=qid,
            )
    return linked


class BatchCommonsCategoryResolver:
    """Injectable exact resolver backed by deterministic cached SPARQL queries."""

    def __init__(self, client: SparqlClient, *, batch_size: int = 32) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self.client = client
        self.batch_size = batch_size

    def resolve_many(
        self, values: Sequence[str]
    ) -> Mapping[str, EntityLinkEvidence]:
        return link_commons_categories(values, self.client, batch_size=self.batch_size)


@dataclass(frozen=True)
class NormalizedClaim:
    subject_qid: str
    property_id: str
    property_label: str
    value_type: str
    value_qid: str | None
    value: str
    label: str
    rank: str
    property_label_language: str = "en"
    label_language: str = "en"
    snak_type: str = "value"

    def __post_init__(self) -> None:
        object.__setattr__(self, "subject_qid", _qid(self.subject_qid, "subject_qid"))
        property_id = _pid(self.property_id, "property_id")
        object.__setattr__(self, "property_id", property_id)
        object.__setattr__(
            self,
            "property_label",
            _human_label(self.property_label, "property_label", property_id),
        )
        object.__setattr__(
            self,
            "property_label_language",
            _english_language(
                self.property_label_language,
                "property_label_language",
            ),
        )
        value_type = _nonempty_string(self.value_type, "value_type")
        if value_type not in _ALLOWED_VALUE_TYPES:
            raise ValueError(
                f"value_type must be one of {sorted(_ALLOWED_VALUE_TYPES)}."
            )
        object.__setattr__(self, "value_type", value_type)
        value = _nonempty_string(self.value, "value")
        value_qid = self.value_qid
        if value_type in _ENTITY_VALUE_TYPES:
            if value_qid is None:
                raise ValueError("Entity value_type requires value_qid.")
            value_qid = _qid(value_qid, "value_qid")
            if value != value_qid:
                raise ValueError("Entity value must equal value_qid.")
        elif value_qid is not None:
            raise ValueError("Literal-like value_type cannot carry value_qid.")
        elif value.casefold() in _UNKNOWN_SENTINELS:
            raise ValueError("value cannot be an unknown-value sentinel.")
        object.__setattr__(self, "value_qid", value_qid)
        object.__setattr__(self, "value", value)
        object.__setattr__(
            self,
            "label",
            _human_label(
                self.label,
                "label",
                value_qid if value_type in _ENTITY_VALUE_TYPES else None,
            ),
        )
        object.__setattr__(
            self,
            "label_language",
            _english_language(self.label_language, "label_language"),
        )
        rank = _nonempty_string(self.rank, "rank")
        if rank not in _ALLOWED_RANKS:
            raise ValueError(f"rank must be one of {sorted(_ALLOWED_RANKS)}.")
        object.__setattr__(self, "rank", rank)
        if self.snak_type != "value":
            raise ValueError(
                "snak_type must be 'value'; unknown and no-value snaks are rejected."
            )


@dataclass(frozen=True)
class WikidataExpansionPolicy:
    allowed_routes: tuple[tuple[str, ...], ...]
    max_knowledge_hops: int
    terminal_value_types: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_knowledge_hops, bool)
            or not isinstance(self.max_knowledge_hops, int)
            or not 1 <= self.max_knowledge_hops <= 3
        ):
            raise ValueError("max_knowledge_hops must be an integer from 1 to 3.")
        if not _is_strict_sequence(self.allowed_routes):
            raise ValueError("allowed_routes must be a non-string sequence.")
        routes_list: list[tuple[str, ...]] = []
        for route in self.allowed_routes:
            if not _is_strict_sequence(route):
                raise ValueError("Each allowed route must be a non-string sequence.")
            routes_list.append(tuple(route))
        routes = tuple(routes_list)
        if not routes:
            raise ValueError("allowed_routes must be nonempty.")
        for route in routes:
            if not 1 <= len(route) <= self.max_knowledge_hops:
                raise ValueError(
                    "Every allowed route length must be from 1 to "
                    "max_knowledge_hops."
                )
            for property_id in route:
                _pid(property_id, "allowed route property")
        if not _is_strict_sequence(self.terminal_value_types):
            raise ValueError("terminal_value_types must be a non-string sequence.")
        terminal_types = tuple(
            _nonempty_string(value_type, "terminal_value_types")
            for value_type in self.terminal_value_types
        )
        if not terminal_types:
            raise ValueError("terminal_value_types must be nonempty.")
        if not all(value_type in _ALLOWED_VALUE_TYPES for value_type in terminal_types):
            raise ValueError("terminal_value_types contains an unsupported value type.")
        object.__setattr__(self, "allowed_routes", routes)
        object.__setattr__(self, "terminal_value_types", terminal_types)


def _claim_key(claim: NormalizedClaim) -> tuple[str, ...]:
    return (
        claim.subject_qid,
        claim.property_id,
        claim.property_label,
        claim.property_label_language,
        claim.value_type,
        claim.value_qid or "",
        claim.value,
        claim.label,
        claim.label_language,
        claim.rank,
        claim.snak_type,
    )


def expand_wikidata_paths(
    root_qid: str,
    policy: WikidataExpansionPolicy,
    claim_provider: ClaimProvider,
) -> list[tuple[NormalizedClaim, ...]]:
    root_qid = _qid(root_qid, "root_qid")
    if not isinstance(policy, WikidataExpansionPolicy):
        raise ValueError("policy must be a WikidataExpansionPolicy.")
    cache: dict[tuple[str, str], tuple[NormalizedClaim, ...]] = {}

    def available(entity_qid: str, property_id: str) -> tuple[NormalizedClaim, ...]:
        key = (entity_qid, property_id)
        if key not in cache:
            raw_claims = claim_provider.claims(entity_qid, property_id)
            if not _is_strict_sequence(raw_claims):
                raise WikidataQueryError(
                    "ClaimProvider must return a non-string sequence."
                )
            if not all(isinstance(claim, NormalizedClaim) for claim in raw_claims):
                raise WikidataQueryError(
                    "ClaimProvider returned a non-NormalizedClaim value."
                )
            matching = {
                claim
                for claim in raw_claims
                if claim.subject_qid == entity_qid
                and claim.property_id == property_id
                and claim.rank != "deprecated"
            }
            if any(claim.rank == "preferred" for claim in matching):
                matching = {
                    claim for claim in matching if claim.rank == "preferred"
                }
            cache[key] = tuple(sorted(matching, key=_claim_key))
        return cache[key]

    complete: set[tuple[NormalizedClaim, ...]] = set()

    def walk(
        route: tuple[str, ...],
        index: int,
        entity_qid: str,
        visited_qids: frozenset[str],
        path: tuple[NormalizedClaim, ...],
    ) -> None:
        property_id = route[index]
        final_hop = index == len(route) - 1
        for claim in available(entity_qid, property_id):
            if claim.subject_qid != entity_qid or claim.property_id != property_id:
                continue
            if claim.value_qid is not None and claim.value_qid in visited_qids:
                continue
            candidate = path + (claim,)
            if final_hop:
                if claim.value_type in policy.terminal_value_types:
                    complete.add(candidate)
                continue
            if claim.value_type not in _ENTITY_VALUE_TYPES or claim.value_qid is None:
                continue
            walk(
                route,
                index + 1,
                claim.value_qid,
                visited_qids | {claim.value_qid},
                candidate,
            )

    accepted: set[tuple[NormalizedClaim, ...]] = set()
    for route in sorted(set(policy.allowed_routes)):
        complete.clear()
        walk(route, 0, root_qid, frozenset({root_qid}), ())
        terminal_truths = {_terminal_truth(path[-1]) for path in complete}
        if len(terminal_truths) == 1:
            accepted.update(complete)
    return sorted(accepted, key=lambda path: tuple(_claim_key(claim) for claim in path))


def _terminal_truth(claim: NormalizedClaim) -> tuple[str, str]:
    if claim.value_type in _ENTITY_VALUE_TYPES:
        return ("entity", claim.value_qid or "")
    return (claim.value_type, claim.value)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _tail_from_claim(claim: NormalizedClaim) -> dict[str, Any]:
    tail: dict[str, Any] = {
        "type": claim.value_type,
        "label": claim.label,
        "value": claim.value,
    }
    if claim.value_qid is not None:
        tail["qid"] = claim.value_qid
    return tail


def claims_to_path_record(
    root: CanonicalVisualRoot,
    claims: Sequence[NormalizedClaim],
) -> dict[str, Any]:
    if not isinstance(root, CanonicalVisualRoot):
        raise ValueError("root must be a CanonicalVisualRoot.")
    if not _is_strict_sequence(claims):
        raise ValueError("claims must be a non-string sequence.")
    claims = tuple(claims)
    if not claims or not all(isinstance(claim, NormalizedClaim) for claim in claims):
        raise ValueError("claims must be a nonempty sequence of NormalizedClaim values.")

    current_qid = root.root_entity_id
    current_label = root.root_entity_label
    path: list[dict[str, Any]] = []
    for index, claim in enumerate(claims):
        if claim.subject_qid != current_qid:
            raise ValueError("claims must form a contiguous path from the root QID.")
        tail = _tail_from_claim(claim)
        path.append(
            {
                "root": {"qid": current_qid, "label": current_label},
                "property": {
                    "id": claim.property_id,
                    "label": claim.property_label,
                    "question_label": claim.property_label,
                    "answer_type": claim.value_type,
                },
                "tail": tail,
                "rank": claim.rank,
            }
        )
        if index < len(claims) - 1 and claim.value_qid is None:
            raise ValueError("Every nonterminal claim must have value_qid.")
        current_qid = claim.value_qid or ""
        current_label = claim.label

    components = hop_components(root, len(claims))
    scene_graph_path = [asdict(edge) for edge in root.scene_graph_path]
    return {
        "root": {"qid": root.root_entity_id, "label": root.root_entity_label},
        "path": path,
        "route_properties": [claim.property_id for claim in claims],
        "final_answer": dict(path[-1]["tail"]),
        "image": {
            "image_id": root.image_id,
            "file_name": Path(root.image_path).name,
            "image_path": root.image_path,
            "url": root.image_url,
        },
        "image_id": root.image_id,
        "image_path": root.image_path,
        "image_width": root.image_width,
        "image_height": root.image_height,
        "image_sha256": root.image_sha256,
        "image_attribution": _plain(root.image_attribution),
        "annotation_evidence": _plain(root.source_annotation),
        "scene_graph_path": scene_graph_path,
        "hop_components": components,
        "has_scene_graph": bool(scene_graph_path),
        "linking_evidence": asdict(root.linking_evidence),
    }


__all__ = [
    "BatchCommonsCategoryResolver",
    "BatchWordNetP8814Resolver",
    "ClaimProvider",
    "CommonsCategoryResolver",
    "EntityLinkError",
    "NormalizedClaim",
    "RequestsSparqlClient",
    "SparqlClient",
    "WikidataExpansionPolicy",
    "WikidataQueryError",
    "WordNetEntityResolver",
    "claims_to_path_record",
    "expand_wikidata_paths",
    "link_commons_category",
    "link_commons_categories",
    "link_wordnet_synset",
    "link_wordnet_synsets",
    "normalize_commons_category",
    "wordnet_synset_id",
]

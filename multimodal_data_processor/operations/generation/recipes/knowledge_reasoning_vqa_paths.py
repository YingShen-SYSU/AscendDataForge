from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .knowledge_reasoning_vqa_choices import (
    balanced_answer_view,
    typed_answer_options,
)
from .knowledge_reasoning_vqa_inaturalist_templates import (
    inaturalist_question_template_policy,
    is_inaturalist_question_template_usable_path,
    with_inaturalist_reasonvqa_template_defaults,
)
from .knowledge_reasoning_vqa_templates import (
    TemplateEntity,
    TemplateProperty,
    question_for_route,
)
from multimodal_data_processor.utils.qae_materialization import materialize_qae_units


ReasonVqaConfigDefaults = Callable[[dict[str, Any]], dict[str, Any]]
ReasonVqaPathUsability = Callable[[dict[str, Any], dict[str, Any]], bool]


def _copy_reasonvqa_config(config: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(config)


def _copy_evidence_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy_evidence_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy_evidence_value(item) for item in value]
    return deepcopy(value)


def _apply_config_defaults(
    config: dict[str, Any],
    config_defaults: ReasonVqaConfigDefaults,
) -> dict[str, Any]:
    resolved = config_defaults(_copy_reasonvqa_config(config))
    if not isinstance(resolved, dict):
        raise ValueError("config_defaults must return a dict.")
    return _copy_reasonvqa_config(resolved)


def _path_is_question_usable(
    path_record: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    if bool(config.get("filter_template_usable_paths", True)):
        return is_inaturalist_question_template_usable_path(
            path_record,
            inaturalist_question_template_policy(config),
        )
    return True


def generate_reasonvqa_rows_from_wikidata_paths(
    *,
    path_records: list[dict[str, Any]],
    config: dict[str, Any],
    recipe: str,
    generator_prompt_version: str,
    schema_version: str,
    params: dict[str, Any],
    config_defaults: ReasonVqaConfigDefaults = (
        with_inaturalist_reasonvqa_template_defaults
    ),
    path_is_usable: ReasonVqaPathUsability = _path_is_question_usable,
) -> list[dict[str, Any]]:
    config = _apply_config_defaults(config, config_defaults)
    usable_paths = [
        path
        for path in path_records
        if path_is_usable(path, _copy_reasonvqa_config(config))
    ]
    policy = difficulty_policy(config)
    drop_without_hard_negatives = bool(
        policy.get("drop_rows_without_hard_negatives", False)
    )
    rows = []
    for index, path in enumerate(usable_paths):
        try:
            rows.append(
                generate_reasonvqa_row_from_wikidata_path(
                    path_record=dict(path),
                    all_path_records=usable_paths,
                    row_index=index,
                    config=config,
                    recipe=recipe,
                    generator_prompt_version=generator_prompt_version,
                    schema_version=schema_version,
                    params=params,
                    config_defaults=_copy_reasonvqa_config,
                )
            )
        except ValueError as exc:
            if drop_without_hard_negatives and "Not enough typed distractors" in str(exc):
                continue
            raise
    return rows


def generate_reasonvqa_row_from_wikidata_path(
    *,
    path_record: dict[str, Any],
    all_path_records: list[dict[str, Any]],
    row_index: int,
    config: dict[str, Any],
    recipe: str,
    generator_prompt_version: str,
    schema_version: str,
    params: dict[str, Any],
    config_defaults: ReasonVqaConfigDefaults = (
        with_inaturalist_reasonvqa_template_defaults
    ),
) -> dict[str, Any]:
    config = _apply_config_defaults(config, config_defaults)
    visual_anchor_template = path_record.get("visual_anchor_template")
    if visual_anchor_template is not None:
        if (
            not isinstance(visual_anchor_template, str)
            or not visual_anchor_template.strip()
        ):
            raise ValueError("visual_anchor_template must be a nonempty string.")
        config = dict(config)
        config["visual_anchor_template"] = visual_anchor_template.strip()
    route = property_route(path_record)
    path = path_triples(path_record)
    hop, has_scene_graph, resolved_hop_components = _resolved_hop_contract(
        path_record,
        route,
        path,
    )
    final_property = property_from_triple(path[-1])
    final_answer = answer_text(path_record)
    question_id = int(path_record.get("question_id", row_index))
    root_entity = root_template_entity(path_record, config)
    route_entities = route_template_entities(path_record, config)
    question_variant = int(path_record.get("question_variant", row_index))
    property_catalog = PathPropertyCatalog(path)
    question = question_for_route(
        root_entity,
        route,
        property_catalog,
        question_variant,
        config,
        route_entities,
    )
    answer_type = answer_type_from_triple(path[-1])
    policy = difficulty_policy(config)
    negative_strategy = str(
        path_record.get("synthetic_strategy")
        or policy.get("negative_strategy")
        or "same_route_property"
    )
    answers = typed_answer_options(
        answer=final_answer,
        answer_type=answer_type,
        property_id=final_property.property_id,
        kg_paths=all_path_records,
        reference_path_record=path_record,
        candidate_values=choice_candidates(path_record, route),
        negative_strategy=negative_strategy,
        max_taxonomy_distance=policy.get("max_taxonomy_distance"),
    )
    answers, correct = balanced_answer_view(
        answer=final_answer,
        answers=answers,
        question_id=question_id,
    )
    categories = category_ids(path_record, config, final_property.property_id)
    image_id, image_name, image_path, image_url = image_fields(
        path_record,
        question_id,
        default_image_dir(config),
    )
    source = image_source(config)
    route_labels = [entity.label for entity in route_entities]
    kg_source = str(path_record.get("source") or "wikidata_sparql_whitelist_paths")
    image_ref = {
        "image_id": image_id,
        "image_path": image_path,
        "image_url": image_url,
        "source": source,
    }
    image_sha256 = path_record.get("image_sha256")
    if image_sha256 is not None:
        image_ref["image_sha256"] = image_sha256
    image_attribution = path_record.get("image_attribution")
    if isinstance(image_attribution, Mapping):
        copied_attribution = _copy_evidence_value(image_attribution)
        image_ref["attribution"] = deepcopy(copied_attribution)
        image_ref["image_attribution"] = deepcopy(copied_attribution)
    image_archive_uri = config.get("image_archive_uri")
    if image_archive_uri is not None:
        image_ref["image_archive_uri"] = image_archive_uri
    kg_evidence = {
        "entity_id": root_entity.entity_id,
        "property_route": route,
        "route": route_labels,
        "path": path,
    }
    structured_evidence = {
        "annotation": _copy_evidence_value(path_record.get("annotation_evidence")),
        "scene_graph_path": _copy_evidence_value(path_record.get("scene_graph_path")),
        "hop_components": _copy_evidence_value(resolved_hop_components),
    }
    evidence_refs = {
        "image": deepcopy(image_ref),
        "kg": deepcopy(kg_evidence),
        "kg_route": deepcopy(route_labels),
        "kg_property_route": deepcopy(route),
        "kg_path": deepcopy(path),
        **deepcopy(structured_evidence),
    }
    quality_scores = {
        "generation_success": 1.0,
        "route_verified": 1.0,
        "answer_unique": 1.0,
        "hard_negative_count": max(0, len(answers) - 1),
    }
    template_version = str(config.get("template_version") or generator_prompt_version)
    reasoning_unit = {
        "reasoning_unit_id": f"krvqa_reason_{question_id:06d}",
        "hop": hop,
        "entity_id": root_entity.entity_id,
        "entity_name": root_entity.label,
        "property_route": route,
        "route": route_labels,
        "program_answer": final_answer,
        "kg_path": path,
        "evidence_refs": deepcopy(evidence_refs),
    }
    qa_unit = {
        "unit_id": f"krvqa_unit_{question_id:06d}",
        "triplet_id": f"krvqa_tri_{question_id:06d}",
        "question": question,
        "answer": final_answer,
        "choices": answers,
        "correct": correct,
        "hop": hop,
        "triplet_type": "single_hop" if hop == 1 else "multihop",
        "question_type": "knowledge_reasoning_vqa",
        "evidence_refs": deepcopy(evidence_refs),
        "reasoning_units": [deepcopy(reasoning_unit)],
    }
    materialization_result = materialize_qae_units(
        [qa_unit],
        materialization_mode="KG_PATH_BINDING",
        triplet_id_prefix="krvqa_tri",
    )
    provenance = {
        "sample_id": str(path_record.get("sample_id") or image_id),
        "source_id": image_id,
        "source_uri_or_hash": image_url,
        "modality": ["image", "text"],
        "recipe": recipe,
        "template_version": template_version,
        "generator_prompt_version": generator_prompt_version,
        "schema_version": schema_version,
        "kg_adapter": kg_source,
        "difficulty_policy": policy,
        "hop": hop,
        "image_source": {
            "source": source,
            "url": image_url,
            "entity_id": root_entity.entity_id,
            "entity_name": root_entity.label,
        },
        "evidence_refs": deepcopy(evidence_refs),
        "quality_scores": quality_scores,
        "filter_versions": list(params.get("filter_versions") or []),
        "audit_status": "auto_pass",
        "intended_split": params.get("intended_split"),
    }
    if image_sha256 is not None:
        provenance["image_source"]["image_sha256"] = image_sha256
    if isinstance(image_attribution, Mapping):
        provenance["image_source"]["attribution"] = deepcopy(copied_attribution)
        provenance["image_source"]["image_attribution"] = deepcopy(
            copied_attribution
        )
    if image_archive_uri is not None:
        provenance["image_source"]["image_archive_uri"] = image_archive_uri
    row = dict(path_record)
    if "annotation_evidence" in path_record:
        row["annotation_evidence"] = deepcopy(structured_evidence["annotation"])
    if "scene_graph_path" in path_record:
        row["scene_graph_path"] = deepcopy(structured_evidence["scene_graph_path"])
    if resolved_hop_components is not None:
        row["hop_components"] = deepcopy(structured_evidence["hop_components"])
    if isinstance(image_attribution, Mapping):
        row["image_attribution"] = deepcopy(copied_attribution)
    row.update(
        {
            "question_id": question_id,
            "question": question,
            "image_id": image_id,
            "image_name": image_name,
            "image_path": image_path,
            "image_url": image_url,
            "source": source,
            "answers": answers,
            "correct": correct,
            "categories": categories,
            "hop": hop,
            "property_route": route,
            "property_id": final_property.property_id,
            "property_label": final_property.label,
            "entity_id": root_entity.entity_id,
            "entity_name": root_entity.label,
            "route": route_labels,
            "has_scene_graph": has_scene_graph,
            "program_answer": final_answer,
            "route_verified": True,
            "difficulty": {
                "negative_strategy": negative_strategy,
                "max_taxonomy_distance": policy.get("max_taxonomy_distance"),
                "hop": hop,
                "property_route": route,
                "question_variant": question_variant,
            },
            "qa_units": [deepcopy(qa_unit)],
            "reasoning_units": deepcopy(materialization_result["reasoning_units"]),
            "qae_triplets": deepcopy(materialization_result["qae_triplets"]),
            "materialization_result": deepcopy(materialization_result),
            "materialization_mode": materialization_result["materialization_mode"],
            "materialization_metrics": materialization_result["global_metrics"],
            "evidence_refs": deepcopy(evidence_refs),
            "quality_scores": quality_scores,
            "audit_status": "auto_pass",
            "provenance": provenance,
            "recipe": recipe,
            "schema_version": schema_version,
            "generator_model": None,
            "generator_prompt_version": generator_prompt_version,
        }
    )
    return row


def _resolved_hop_contract(
    path_record: dict[str, Any],
    route: list[str],
    path: list[dict[str, Any]],
) -> tuple[int, bool, dict[str, int] | None]:
    if "hop_components" not in path_record:
        return len(route), bool(path_record.get("has_scene_graph", False)), None

    raw_components = path_record.get("hop_components")
    if not isinstance(raw_components, Mapping):
        raise ValueError("hop_components must be a mapping.")
    components = {}
    for field_name in ("scene_graph_hops", "knowledge_hops", "total_hops"):
        value = raw_components.get(field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"hop_components.{field_name} must be a nonnegative integer."
            )
        components[field_name] = value

    if (
        components["knowledge_hops"] != len(route)
        or components["knowledge_hops"] != len(path)
    ):
        raise ValueError(
            "hop_components.knowledge_hops must equal property route and path lengths."
        )
    if components["total_hops"] != (
        components["scene_graph_hops"] + components["knowledge_hops"]
    ):
        raise ValueError(
            "hop_components.total_hops must equal scene_graph_hops + knowledge_hops."
        )
    if not 1 <= components["total_hops"] <= 3:
        raise ValueError("hop_components.total_hops must be in the range 1..3.")

    has_scene_graph = components["scene_graph_hops"] > 0
    if "has_scene_graph" in path_record:
        explicit_has_scene_graph = path_record.get("has_scene_graph")
        if type(explicit_has_scene_graph) is not bool:
            raise ValueError(
                "has_scene_graph must be a bool when hop_components is present."
            )
        if explicit_has_scene_graph != has_scene_graph:
            raise ValueError("has_scene_graph conflicts with hop_components.")

    scene_graph_hops = components["scene_graph_hops"]
    raw_scene_graph_path = path_record.get("scene_graph_path")
    if scene_graph_hops > 0 and raw_scene_graph_path is None:
        raise ValueError(
            "scene_graph_path is required when hop_components.scene_graph_hops is positive."
        )
    if raw_scene_graph_path is not None:
        if isinstance(raw_scene_graph_path, (str, bytes)) or not isinstance(
            raw_scene_graph_path,
            Sequence,
        ):
            raise ValueError("scene_graph_path must be a non-string sequence.")
        if len(raw_scene_graph_path) != scene_graph_hops:
            raise ValueError(
                "scene_graph_path length must equal hop_components.scene_graph_hops."
            )
        if not all(isinstance(entry, Mapping) for entry in raw_scene_graph_path):
            raise ValueError("scene_graph_path entries must be Mapping values.")
    return components["total_hops"], has_scene_graph, components


class PathPropertyCatalog:
    def __init__(self, path: list[dict[str, Any]]):
        self._properties = {
            property_from_triple(triple).property_id: property_from_triple(triple)
            for triple in path
        }

    def property(self, property_id: str) -> TemplateProperty:
        try:
            return self._properties[property_id]
        except KeyError as exc:
            raise ValueError(f"Unknown path property: {property_id}") from exc


def property_route(path_record: dict[str, Any]) -> list[str]:
    route = path_record.get("route_properties")
    if not isinstance(route, list):
        route = [
            str(triple.get("property", {}).get("id") or "")
            for triple in path_triples(path_record)
        ]
    route = [str(item).strip() for item in route if str(item).strip()]
    if not route:
        raise ValueError("Wikidata path record requires route_properties.")
    if not all(item.startswith("P") for item in route):
        raise ValueError("Wikidata path route must contain property ids.")
    return route


def path_triples(path_record: dict[str, Any]) -> list[dict[str, Any]]:
    raw_path = path_record.get("path")
    if not isinstance(raw_path, list) or not raw_path:
        raise ValueError("Wikidata path record requires a non-empty path.")
    return [dict(triple) for triple in raw_path]


def root_template_entity(
    path_record: dict[str, Any],
    config: dict[str, Any],
) -> TemplateEntity:
    root = path_record.get("root") or {}
    root_concept = path_record.get("root_concept") or {}
    qid = str(
        root.get("qid")
        or root_concept.get("wikidata_qid")
        or root_concept.get("qid")
        or ""
    ).strip()
    if not qid:
        raise ValueError("Wikidata path record requires root.qid.")
    label = str(
        root.get("label")
        or root_concept.get("label")
        or root_concept.get("taxon_name")
        or qid
    )
    entity_type = str(
        config.get("root_entity_type")
        or root_concept.get("taxon_rank")
        or "taxon"
    )
    return TemplateEntity(
        entity_id=qid,
        label=label,
        entity_type=entity_type,
        domain=str(config.get("root_entity_domain") or "inaturalist"),
    )


def route_template_entities(
    path_record: dict[str, Any],
    config: dict[str, Any],
) -> list[TemplateEntity]:
    entities = [root_template_entity(path_record, config)]
    for index, triple in enumerate(path_triples(path_record), start=1):
        tail = triple.get("tail") or {}
        tail_qid = str(tail.get("qid") or "").strip()
        label = str(tail.get("label") or tail.get("value") or tail_qid or f"answer_{index}")
        entity_id = tail_qid or f"literal:{index}:{label}"
        entity_type = (
            "wikidata_entity"
            if str(tail.get("type") or "") == "wikidata_entity"
            else answer_type_from_triple(triple)
        )
        entities.append(
            TemplateEntity(
                entity_id=entity_id,
                label=label,
                entity_type=entity_type,
                domain=str(config.get("root_entity_domain") or "inaturalist"),
            )
        )
    return entities


def property_from_triple(triple: dict[str, Any]) -> TemplateProperty:
    raw_property = triple.get("property") or {}
    property_id = str(raw_property.get("id") or "").strip()
    if not property_id:
        raise ValueError(f"Path triple lacks property id: {triple}")
    label = str(raw_property.get("label") or property_id)
    return TemplateProperty(
        property_id=property_id,
        label=label,
        question_label=str(raw_property.get("question_label") or label),
    )


def answer_type_from_triple(triple: dict[str, Any]) -> str:
    raw_property = triple.get("property") or {}
    answer_type = str(raw_property.get("answer_type") or "").strip()
    if answer_type:
        return answer_type
    tail = triple.get("tail") or {}
    return str(tail.get("type") or "literal")


def answer_text(path_record: dict[str, Any]) -> str:
    final_answer = path_record.get("final_answer") or path_triples(path_record)[-1].get("tail") or {}
    value = final_answer.get("label") or final_answer.get("value") or final_answer.get("qid")
    if value is None or not str(value).strip():
        raise ValueError("Wikidata path record requires a final_answer label/value.")
    return str(value)


def category_ids(
    path_record: dict[str, Any],
    config: dict[str, Any],
    property_id: str,
) -> list[int]:
    row_categories = path_record.get("categories")
    if row_categories:
        return [int(category_id) for category_id in row_categories]
    category_ids_by_property = config.get("category_ids_by_property")
    if (
        isinstance(category_ids_by_property, dict)
        and property_id in category_ids_by_property
    ):
        category_values = category_ids_by_property[property_id]
        if category_values:
            return [int(category_id) for category_id in category_values]
    raise ValueError(
        "recipe_config.category_ids_by_property must provide category ids "
        f"for property {property_id}."
    )


def default_image_dir(config: dict[str, Any]) -> Path:
    image_dir = config.get("image_dir")
    if image_dir:
        return Path(image_dir)
    export_dir = config.get("export_dir")
    if export_dir:
        return Path(export_dir) / "images"
    raise ValueError("recipe_config.image_dir or recipe_config.export_dir is required.")


def image_fields(
    path_record: dict[str, Any],
    question_id: int,
    default_image_dir: Path,
) -> tuple[str, str, str, str]:
    image = path_record.get("image") or {}
    metadata = image.get("metadata") or {}
    image_id = str(
        image.get("image_id")
        or image.get("id")
        or metadata.get("id")
        or path_record.get("image_id")
        or question_id
    )
    file_name = str(
        image.get("file_name")
        or metadata.get("file_name")
        or path_record.get("image_name")
        or f"{image_id}.jpg"
    )
    image_name = Path(file_name).name
    image_path = str(
        image.get("image_path")
        or image.get("path")
        or path_record.get("image_path")
        or default_image_dir / file_name
    )
    image_url = str(
        image.get("url")
        or image.get("image_url")
        or metadata.get("url")
        or path_record.get("image_url")
        or file_name
    )
    return image_id, image_name, image_path, image_url


def image_source(config: dict[str, Any]) -> str:
    source = config.get("image_source")
    if not source:
        raise ValueError("recipe_config.image_source is required.")
    return str(source)


def choice_candidates(
    path_record: dict[str, Any],
    route: list[str],
) -> list[Any]:
    raw_candidates = path_record.get("choice_candidates")
    if not raw_candidates:
        return []
    if not isinstance(raw_candidates, list):
        raise ValueError("path_record.choice_candidates must be a list.")
    final_property = route[-1] if route else ""
    candidates = []
    for candidate in raw_candidates:
        if not isinstance(candidate, dict):
            candidates.append(candidate)
            continue
        property_id = str(candidate.get("property_id") or final_property)
        candidate_route = candidate.get("route_properties")
        if property_id != final_property:
            continue
        if isinstance(candidate_route, list) and [
            str(item) for item in candidate_route
        ] != route:
            continue
        candidates.append(candidate)
    return candidates


def difficulty_policy(config: dict[str, Any]) -> dict[str, Any]:
    incoming = config.get("difficulty_policy")
    if incoming is None:
        return {}
    if isinstance(incoming, dict):
        return dict(incoming)
    raise ValueError("recipe_config.difficulty_policy must be a dict.")


__all__ = [
    "PathPropertyCatalog",
    "answer_text",
    "generate_reasonvqa_row_from_wikidata_path",
    "generate_reasonvqa_rows_from_wikidata_paths",
    "property_route",
    "route_template_entities",
    "root_template_entity",
]

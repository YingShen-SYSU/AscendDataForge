from __future__ import annotations

from copy import deepcopy
import sys
from pathlib import Path
from typing import Any

RECIPE_DIR = Path(__file__).resolve().parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))
from knowledge_reasoning_vqa_inaturalist_properties import (  # noqa: E402
    INATURALIST_INTERMEDIATE_PROPERTY_IDS,
    INATURALIST_LINKING_ONLY_PROPERTY_IDS,
    INATURALIST_QA_PROPERTY_IDS,
)


INATURALIST_TEMPLATE_VERSION = "inat-reasonvqa-template-v1"

INATURALIST_QA_QUESTION_TEMPLATES = {
    "P141": {
        "main": "What is the IUCN conservation status of {subject}?",
        "sub_clause": "the IUCN conservation status of {subject}",
    },
    "P3648": {
        "main": "What NatureServe conservation status is assigned to {subject}?",
        "sub_clause": "the NatureServe conservation status assigned to {subject}",
    },
    "P7603": {
        "main": "Which CITES Appendix lists {subject}?",
        "sub_clause": "the CITES Appendix listing {subject}",
    },
    "P1034": {
        "main": "What is the main food source of {subject}?",
        "sub_clause": "the main food source of {subject}",
    },
    "P1703": {
        "main": "What pollinates {subject}?",
        "sub_clause": "the pollinator of {subject}",
    },
    "P1704": {
        "main": "What does {subject} pollinate?",
        "sub_clause": "the organism pollinated by {subject}",
    },
    "P183": {
        "main": "Where is {subject} endemic?",
        "sub_clause": "the place where {subject} is endemic",
    },
    "P2974": {
        "main": "What habitat is associated with {subject}?",
        "sub_clause": "the habitat associated with {subject}",
    },
    "P2975": {
        "main": "What host is associated with {subject}?",
        "sub_clause": "the host associated with {subject}",
    },
    "P9566": {
        "main": "What diel cycle is associated with {subject}?",
        "sub_clause": "the diel cycle associated with {subject}",
    },
    "P9714": {
        "main": "What is the taxon range of {subject}?",
        "sub_clause": "the taxon range of {subject}",
    },
    "P105": {
        "main": "What taxon rank does {subject} have?",
        "sub_clause": "the taxon rank of {subject}",
    },
    "P171": {
        "main": "Which parent taxon contains {subject}?",
        "sub_clause": "the parent taxon containing {subject}",
    },
    "P1843": {
        "main": "What is a common English name for {subject}?",
        "sub_clause": "a common English name for {subject}",
    },
    "P225": {
        "main": "What is the scientific name of {subject}?",
        "sub_clause": "the scientific name of {subject}",
    },
    "P3741": {
        "main": "How are the seeds of {subject} dispersed?",
        "sub_clause": "the seed dispersal mode of {subject}",
    },
    "P783": {
        "main": "What hymenium type does {subject} have?",
        "sub_clause": "the hymenium type of {subject}",
    },
    "P784": {
        "main": "What mushroom cap shape does {subject} have?",
        "sub_clause": "the mushroom cap shape of {subject}",
    },
    "P785": {
        "main": "What hymenium attachment does {subject} have?",
        "sub_clause": "the hymenium attachment of {subject}",
    },
    "P786": {
        "main": "What stipe character does {subject} have?",
        "sub_clause": "the stipe character of {subject}",
    },
    "P787": {
        "main": "What spore print color does {subject} have?",
        "sub_clause": "the spore print color of {subject}",
    },
    "P788": {
        "main": "What mushroom ecological type does {subject} have?",
        "sub_clause": "the mushroom ecological type of {subject}",
    },
    "P2250": {
        "main": "What is the life expectancy of {subject}?",
        "sub_clause": "the life expectancy of {subject}",
    },
    "P3063": {
        "main": "What is the gestation period of {subject}?",
        "sub_clause": "the gestation period of {subject}",
    },
    "P4214": {
        "main": "What is the longest observed lifespan of {subject}?",
        "sub_clause": "the longest observed lifespan of {subject}",
    },
    "P7725": {
        "main": "What litter size is associated with {subject}?",
        "sub_clause": "the litter size associated with {subject}",
    },
    "P7770": {
        "main": "What is the egg incubation period of {subject}?",
        "sub_clause": "the egg incubation period of {subject}",
    },
    "P10906": {
        "main": "What foliage type does {subject} have?",
        "sub_clause": "the foliage type of {subject}",
    },
    "P11220": {
        "main": "What fruit color does {subject} have?",
        "sub_clause": "the fruit color of {subject}",
    },
    "P12616": {
        "main": "What leaf morphology does {subject} have?",
        "sub_clause": "the leaf morphology of {subject}",
    },
    "P2827": {
        "main": "What flower color does {subject} have?",
        "sub_clause": "the flower color of {subject}",
    },
    "P4000": {
        "main": "What fruit type does {subject} have?",
        "sub_clause": "the fruit type of {subject}",
    },
    "P2043": {
        "main": "What length is recorded for {subject}?",
        "sub_clause": "the recorded length of {subject}",
    },
    "P2048": {
        "main": "What height is recorded for {subject}?",
        "sub_clause": "the recorded height of {subject}",
    },
    "P2050": {
        "main": "What wingspan is recorded for {subject}?",
        "sub_clause": "the recorded wingspan of {subject}",
    },
    "P2067": {
        "main": "What mass is recorded for {subject}?",
        "sub_clause": "the recorded mass of {subject}",
    },
    "P2839": {
        "main": "What gait is associated with {subject}?",
        "sub_clause": "the gait associated with {subject}",
    },
    "P3512": {
        "main": "What means of locomotion is associated with {subject}?",
        "sub_clause": "the means of locomotion associated with {subject}",
    },
    "P2341": {
        "main": "Where is {subject} indigenous?",
        "sub_clause": "the place where {subject} is indigenous",
    },
    "P5588": {
        "main": "Where is {subject} invasive?",
        "sub_clause": "the place where {subject} is invasive",
    },
    "P11801": {
        "main": "What visits {subject}?",
        "sub_clause": "the organism that visits {subject}",
    },
    "P7047": {
        "main": "What enemy is associated with {subject}?",
        "sub_clause": "the enemy associated with {subject}",
    },
    "P1672": {
        "main": "What is {subject} a source of?",
        "sub_clause": "the substance or product sourced from {subject}",
    },
    "P366": {
        "main": "What use is associated with {subject}?",
        "sub_clause": "the use associated with {subject}",
    },
    "P789": {
        "main": "What edibility is associated with {subject}?",
        "sub_clause": "the edibility of {subject}",
    },
    "P1606": {
        "main": "What is {subject} a natural reservoir of?",
        "sub_clause": "the organism or pathogen for which {subject} is a natural reservoir",
    },
    "P3335": {
        "main": "What hazard is associated with {subject}?",
        "sub_clause": "the hazard associated with {subject}",
    },
    "P4733": {
        "main": "What sound is produced by {subject}?",
        "sub_clause": "the sound produced by {subject}",
    },
    "P5872": {
        "main": "What smell is associated with {subject}?",
        "sub_clause": "the smell associated with {subject}",
    },
}

INATURALIST_ROUTE_SUBJECT_TEMPLATES = {
    ("P171",): "the parent taxon of {subject}",
    ("P171", "P171"): "the taxonomic group two levels above {subject}",
}

INATURALIST_ROUTE_QUESTION_TEMPLATE_OVERRIDES = {
    "P171 -> P141": (
        "What is the IUCN conservation status of the parent taxon of "
        "{subject}?"
    ),
    "P171 -> P1843": (
        "What is a common English name for the parent taxon of {subject}?"
    ),
    "P171 -> P225": (
        "What is the scientific name of the parent taxon of {subject}?"
    ),
    "P171 -> P171 -> P141": (
        "What is the IUCN conservation status of the taxonomic group "
        "two levels above {subject}?"
    ),
    "P171 -> P171 -> P1843": (
        "What is a common English name for the taxonomic group two "
        "levels above {subject}?"
    ),
    "P171 -> P171 -> P225": (
        "What is the scientific name of the taxonomic group two levels "
        "above {subject}?"
    ),
}


def inaturalist_reasonvqa_template_defaults() -> dict[str, Any]:
    return {
        "template_version": INATURALIST_TEMPLATE_VERSION,
        "visual_anchor_template": "the species shown in the image",
        "difficulty_policy": {
            "negative_strategy": "wikidata_taxonomy_neighbors",
            "max_taxonomy_distance": "family",
            "drop_rows_without_hard_negatives": True,
        },
        "question_templates": deepcopy(INATURALIST_QA_QUESTION_TEMPLATES),
        "route_question_templates": _inaturalist_route_question_templates(),
        "intermediate_property_ids": list(INATURALIST_INTERMEDIATE_PROPERTY_IDS),
        "linking_only_property_ids": list(INATURALIST_LINKING_ONLY_PROPERTY_IDS),
    }


def _inaturalist_route_question_templates() -> dict[str, str]:
    route_templates = {}
    for route_prefix, route_subject in INATURALIST_ROUTE_SUBJECT_TEMPLATES.items():
        for final_property_id in INATURALIST_QA_PROPERTY_IDS:
            main_template = INATURALIST_QA_QUESTION_TEMPLATES[final_property_id]["main"]
            route_key = " -> ".join((*route_prefix, final_property_id))
            route_templates[route_key] = _route_question_from_main(
                main_template,
                route_subject,
            )
    route_templates.update(INATURALIST_ROUTE_QUESTION_TEMPLATE_OVERRIDES)
    return route_templates


def _route_question_from_main(main_template: str, route_subject: str) -> str:
    return " ".join(main_template.format(subject=route_subject).split())


def with_inaturalist_reasonvqa_template_defaults(
    config: dict[str, Any],
) -> dict[str, Any]:
    merged = inaturalist_reasonvqa_template_defaults()
    incoming = deepcopy(config)
    for key, value in incoming.items():
        if key in {"question_templates", "route_question_templates"}:
            base_templates = dict(merged.get(key) or {})
            if isinstance(value, dict):
                base_templates.update(value)
            merged[key] = base_templates
        else:
            merged[key] = value
    return merged


def inaturalist_question_template_policy(
    config: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    templates = (config or inaturalist_reasonvqa_template_defaults()).get(
        "question_templates",
        {},
    )
    template_property_ids = [str(property_id) for property_id in templates]
    raw_intermediate_property_ids = (config or {}).get(
        "intermediate_property_ids",
        INATURALIST_INTERMEDIATE_PROPERTY_IDS,
    )
    raw_linking_only_property_ids = (config or {}).get(
        "linking_only_property_ids",
        INATURALIST_LINKING_ONLY_PROPERTY_IDS,
    )
    intermediate_property_ids = [
        str(property_id) for property_id in raw_intermediate_property_ids
    ]
    linking_only_property_ids = [
        str(property_id) for property_id in raw_linking_only_property_ids
    ]
    final_property_ids = [
        property_id
        for property_id in template_property_ids
        if property_id not in linking_only_property_ids
    ]
    return {
        "intermediate_property_ids": intermediate_property_ids,
        "final_property_ids": final_property_ids,
        "linking_only_property_ids": linking_only_property_ids,
    }


def is_inaturalist_question_template_usable_path(
    path: dict[str, Any],
    policy: dict[str, list[str]] | None = None,
) -> bool:
    template_policy = policy or inaturalist_question_template_policy()
    route = [str(item) for item in path.get("route_properties") or []]
    if not route:
        return False
    if route[-1] not in set(template_policy["final_property_ids"]):
        return False
    return all(
        property_id in set(template_policy["intermediate_property_ids"])
        for property_id in route[:-1]
    )


__all__ = [
    "INATURALIST_TEMPLATE_VERSION",
    "INATURALIST_INTERMEDIATE_PROPERTY_IDS",
    "INATURALIST_LINKING_ONLY_PROPERTY_IDS",
    "INATURALIST_QA_PROPERTY_IDS",
    "INATURALIST_QA_QUESTION_TEMPLATES",
    "inaturalist_reasonvqa_template_defaults",
    "inaturalist_question_template_policy",
    "is_inaturalist_question_template_usable_path",
    "with_inaturalist_reasonvqa_template_defaults",
]

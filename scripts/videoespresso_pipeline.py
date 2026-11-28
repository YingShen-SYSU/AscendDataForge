from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import ray

from multimodal_data_processor.core.dataset import MultimodalDataset
from multimodal_data_processor.operations.augmentation.video_cot_evidence_annotation_operation import (
    VIDEOESPRESSO_HIGH_LEVEL_TASKS,
    TASK_SUPPORT_LEVEL_RANK,
    VIDEOESPRESSO_TASK_TAXONOMY,
    canonicalize_videoespresso_task,
)
from multimodal_data_processor.operations.augmentation.video_qae_materialization_operation import (
    parse_llm_json_payload,
)
from multimodal_data_processor.operations.augmentation.videoespresso_qa_generation_filtering_operation import (
    VideoEspressoQaGenerationFilteringOperation,
)
from multimodal_data_processor.operations.augmentation.videoespresso_multimodal_cot_evidence_annotation_operation import (
    VideoEspressoMultimodalCotEvidenceAnnotationOperation,
)
from multimodal_data_processor.operations.augmentation.videoespresso_quality_scoring_operation import (
    VideoEspressoQualityScoringOperation,
)
from multimodal_data_processor.operations.cleaning.videoespresso_quality_cleaning_operation import (
    VideoEspressoQualityCleaningOperation,
)
from multimodal_data_processor.operations.generation import SyntheticDataGenerationOperation
from multimodal_data_processor.utils.llm_api_config import (
    create_openai_compatible_client,
    load_openai_compatible_config,
)


DEEPSEEK_CONFIG_PATH = "/data/wenjt/vid-ops/config/deepseek_v4_flash.env"
QWEN3_VL_MODEL_PATH = "/data/llm_models/Qwen3-VL-4B-Instruct"
BGE_M3_MODEL_PATH = "/data/wenjt/vid-ops/model/bge-m3"
GROUNDING_DINO_MODEL_PATH = "/data/wenjt/vid-ops/model/grounding-dino-base"
CLIP_VIT_B32_MODEL_PATH = "/data/wenjt/vid-ops/model/clip-vit-base-patch32"
TASK_MODE_OFFICIAL_ORACLE = "official_oracle"
TASK_MODE_PREDICTED_TASK = "predicted_task"
TASK_MODES = (TASK_MODE_OFFICIAL_ORACLE, TASK_MODE_PREDICTED_TASK)
DEFAULT_PREDICTED_TASK_SLOTS = 3
TASK_SELECTION_SOURCE_CAPTION_HIGH_LEVEL_PRIOR = "caption_high_level_prior"
TASK_SELECTION_SOURCE_CAPTION_HEURISTIC_FALLBACK = (
    "caption_heuristic_fallback_after_task_prediction_failure"
)
OFFICIAL_ALIGNMENT_PRIORITY = {
    "Causal Analysis": 6.0249,
    "Preparation Steps": 5.6912,
    "Event Dynamic": 5.3603,
    "Contextual Analysis": 2.6871,
    "Behavior Analysis": 2.1245,
    "Influence Analysis": 1.0098,
}
HIGH_LEVEL_PRIOR_REPLACEABLE_TASKS = {
    "Narrative Analysis",
    "Event Dynamic",
    "Contextual Analysis",
    "Situation Analysis",
    "Behavior Analysis",
    "Emotion Analysis",
    "Interaction Analysis",
}

CAUSAL_PRIOR_MARKERS = (
    "because",
    "cause",
    "causing",
    "caused",
    "result",
    "resulting",
    "outcome",
    "reaction",
    "reacting",
    "respond",
    "response",
    "warning",
    "prevent",
    "security",
    "motivated",
    "encourage",
    "suggests",
    "suggesting",
    "indicating",
    "implying",
    "leads to",
    "led to",
)
CAUSAL_STATE_MARKERS = (
    "worried",
    "cheerful",
    "smile",
    "smiling",
    "surprised",
    "shock",
    "tense",
    "alert",
    "somber",
    "serious",
    "concerned",
    "curious",
    "gentle expression",
    "expression",
    "gaze",
    "looking",
    "later",
    "same",
)
ROLE_PRIOR_MARKERS = (
    "santa",
    "santa hat",
    "reindeer",
    "gift",
    "sleigh",
    "teacher",
    "teaching",
    "instructor",
    "reporter",
    "interview",
    "police",
    "officer",
    "driver",
    "skier",
    "climber",
    "cook",
    "chef",
    "worker",
    "hard hat",
    "lab coat",
    "business suit",
    "suit",
    "mother",
    "adult",
    "helper",
    "leader",
)
ROLE_ACTION_MARKERS = (
    "wearing",
    "holds",
    "holding",
    "gestures",
    "speaking",
    "stands beside",
    "guiding",
    "helping",
    "carrying",
    "organizing",
    "decorated",
)
INFLUENCE_PRIOR_MARKERS = (
    "respond",
    "response",
    "reaction",
    "watching",
    "looking toward",
    "gaze",
    "gesture",
    "speaking",
    "interview",
    "help",
    "guiding",
    "pointing",
    "influence",
    "affect",
    "encourage",
    "nearby",
    "beside",
)
THEME_PRIOR_MARKERS = (
    "theme",
    "motif",
    "recurring",
    "holiday",
    "christmas",
    "festive",
    "decorated",
    "symbolic",
    "logo",
    "sign",
    "text",
    "banner",
    "news",
    "style",
    "mood",
    "atmosphere",
    "cultural",
    "colombian",
    "showroom",
    "bedroom",
    "hot dog",
)
PREPARATION_PRIOR_MARKERS = (
    "prepare",
    "preparing",
    "setup",
    "arrange",
    "arranges",
    "arranging",
    "ingredient",
    "ingredients",
    "measure",
    "measures",
    "mix",
    "mixes",
    "mixing",
    "add",
    "adds",
    "adding",
    "bowl",
    "flour",
)
PROCEDURE_ORDER_MARKERS = (
    "first",
    "then",
    "next",
    "before",
    "after",
    "finally",
)

CAPTION_FALLBACK_TASK_MARKERS = {
    "Causal Analysis": CAUSAL_PRIOR_MARKERS
    + CAUSAL_STATE_MARKERS
    + ("reacts", "reaction", "outcome"),
    "Role Analysis": ROLE_PRIOR_MARKERS + ROLE_ACTION_MARKERS + ("inspects", "examines"),
    "Preparation Steps": PREPARATION_PRIOR_MARKERS
    + PROCEDURE_ORDER_MARKERS
    + ("harvest", "harvests", "knead", "shape"),
    "Cooking Process": (
        "cook",
        "cooking",
        "chef",
        "kitchen",
        "ingredient",
        "carrot",
        "pan",
        "pot",
        "dough",
        "food",
    ),
    "Interaction Analysis": (
        "conversation",
        "speaking",
        "gestures",
        "responds",
        "reacts",
        "looks toward",
        "eye contact",
        "together",
    ),
    "Emotion Analysis": (
        "smile",
        "smiling",
        "surprised",
        "worried",
        "alarmed",
        "serious expression",
        "curious",
        "relaxed",
    ),
    "Traffic Analysis": (
        "road",
        "traffic",
        "vehicle",
        "car",
        "truck",
        "lane",
        "intersection",
        "parking",
    ),
    "Event Dynamic": (
        "later",
        "then",
        "next",
        "moves",
        "moving",
        "changes",
        "shift",
        "enters",
        "leaves",
        "appears",
    ),
    "Narrative Analysis": (
        "initially",
        "later",
        "finally",
        "sequence",
        "progression",
        "returns",
        "begins",
        "ends",
    ),
    "Contextual Analysis": (
        "setting",
        "background",
        "stage",
        "studio",
        "kitchen",
        "warehouse",
        "school",
        "room",
    ),
}

VIDEOESPRESSO_TASK_CARDS = {
    "Narrative Analysis": {
        "when_to_use": "The captions form a story arc, progression, or before/after narrative.",
        "avoid_when": "Only a static setting or isolated interaction is visible.",
        "positive_cues": ["story progression", "character goal", "scene sequence", "turning point"],
        "example_question": "How does the situation develop across the captions?",
    },
    "Event Dynamic": {
        "when_to_use": "The main reasoning is about motion, state change, or event progression.",
        "avoid_when": "The question mainly asks about intent, theme, context, or social relation.",
        "positive_cues": ["movement", "appearance/disappearance", "before-after state", "event change"],
        "example_question": "How does the visible event change from earlier to later captions?",
    },
    "Preparation Steps": {
        "when_to_use": "The captions show ordered preparation actions or procedural setup.",
        "avoid_when": "The video is generally about cooking but lacks step order or preparation logic.",
        "positive_cues": ["sequence of steps", "setup", "mixing", "arranging", "adding ingredients"],
        "example_question": "What preparation step follows from the earlier visible action?",
    },
    "Causal Analysis": {
        "when_to_use": "A visible cue, expression, setting, warning, or action sequence supports a cause, effect, reason, intent, or prevention inference.",
        "avoid_when": "The answer only describes what changed without explaining why or what consequence follows.",
        "positive_cues": ["why/effect", "reaction", "warning/prevention", "state-to-outcome", "intent cue"],
        "example_question": "What visible cue explains why the later outcome or reaction happens?",
    },
    "Theme Analysis": {
        "when_to_use": "The captions support a broader theme, message, motif, cultural meaning, style shift, or overall situation pattern.",
        "avoid_when": "The question only tracks one object, action, or local event.",
        "positive_cues": ["overall meaning", "recurring motif", "tone/style shift", "symbolic text/sign", "broader implication"],
        "example_question": "What broader theme is suggested by the sequence of captions?",
    },
    "Contextual Analysis": {
        "when_to_use": "The answer depends on setting, scene context, background clues, or situation type.",
        "avoid_when": "The main evidence is interpersonal interaction or temporal change.",
        "positive_cues": ["setting", "environmental clue", "location", "background context"],
        "example_question": "What context is implied by the visible setting and objects?",
    },
    "Influence Analysis": {
        "when_to_use": "One person, object, environmental cue, setting, or prior event visibly affects another action, state, strategy, or perception.",
        "avoid_when": "There is co-presence without a clear influence relation.",
        "positive_cues": ["response to", "affects", "causes another to act", "cue changes behavior", "environment shapes action"],
        "example_question": "How does one visible action influence the later response?",
    },
    "Role Analysis": {
        "when_to_use": "The reasoning identifies visible roles, responsibilities, social/function positions, or role evolution across captions.",
        "avoid_when": "The captions only show generic interaction without role evidence.",
        "positive_cues": ["teacher/instructor", "reporter/interviewee", "Santa/holiday figure", "driver/skier/climber", "leader/helper", "professional attire"],
        "example_question": "What role or responsibility does the visible person appear to take on?",
    },
    "Interaction Analysis": {
        "when_to_use": "The central evidence is reciprocal gaze, gesture, conversation, or response.",
        "avoid_when": "People are merely present; the stronger task is narrative, causal, or contextual.",
        "positive_cues": ["gaze", "gesture", "conversation", "turn-taking", "response"],
        "example_question": "How do the people respond to each other across the captions?",
    },
    "Behavior Analysis": {
        "when_to_use": "The question focuses on visible conduct, body movement, habit, or action pattern.",
        "avoid_when": "The behavior is only evidence for a stronger emotion, role, or interaction task.",
        "positive_cues": ["posture", "gesture", "action pattern", "body movement"],
        "example_question": "What behavior changes across the selected captions?",
    },
    "Emotion Analysis": {
        "when_to_use": "Facial expression, posture, or reaction supports an emotion/state inference.",
        "avoid_when": "The emotion is not visible or is only a minor detail.",
        "positive_cues": ["smile", "surprise", "distress", "relaxed", "worried"],
        "example_question": "How does the person's emotional state appear to change?",
    },
    "Cooking Process": {
        "when_to_use": "The captions show cooking actions, utensils, ingredients, or food preparation.",
        "avoid_when": "Food is present but no cooking/process reasoning is needed.",
        "positive_cues": ["pan", "pot", "ingredient", "stirring", "pouring", "serving"],
        "example_question": "What cooking process is indicated by the visible actions?",
    },
    "Traffic Analysis": {
        "when_to_use": "Road scenes, vehicles, signals, lanes, or traffic conditions drive the reasoning.",
        "avoid_when": "Vehicles are incidental and the main task is narrative/contextual.",
        "positive_cues": ["vehicle", "traffic light", "lane", "road", "parking", "turning"],
        "example_question": "What traffic condition is implied by the vehicle positions?",
    },
    "Situation Analysis": {
        "when_to_use": "The captions require synthesizing the overall situation or practical circumstance.",
        "avoid_when": "A more specific task card such as Traffic, Cooking, or Interaction fits better.",
        "positive_cues": ["overall situation", "practical circumstance", "scene outcome"],
        "example_question": "What situation is implied by the sequence of visible clues?",
    },
}

VIDEOESPRESSO_TASK_PREDICTION_PROMPT = """
You are selecting VideoEspresso task labels for QA generation.

Use only the caption groups below. Do not use benchmark metadata, official
answers, or outside knowledge. Select the top {max_task_slots} task label(s)
that are most strongly supported by multi-caption visual reasoning evidence.

Use these task cards. Choose from this list only:
{task_taxonomy}

Return exactly one JSON object:
{{
  "predicted_tasks": [
    {{
      "task": "Interaction Analysis",
      "support_level": "high",
      "support_score": 0.92,
      "caption_group_ids": ["caption_group_000001"],
      "reason": "The captions show people responding to each other's gaze and gestures."
    }}
  ]
}}

Rules:
0. Official target emphasis: when caption evidence is comparably strong, prefer
   underrepresented Causal Analysis, Preparation Steps, Event Dynamic, and
   Contextual Analysis; never force a task without visible support.
1. Use task names exactly from the taxonomy.
2. support_level must be high, medium, or low.
3. Compare task cards before selecting; do not overuse Interaction Analysis
   unless reciprocal social response is the strongest evidence.
4. Prefer the most specific supported task over a generic nearby task.
5. Select only tasks supported by visible caption evidence.
6. Return the strongest tasks in descending support_score order.
7. Do not let Narrative/Event/Contextual absorb every higher-level case. If the
   captions support why/effect, broader theme, influence, or role/responsibility,
   include the corresponding Causal/Theme/Influence/Role task in the top labels.
8. Causal Analysis can be supported by visible expressions, warnings, reactions,
   prevention cues, intent cues, or state-to-outcome changes; it does not require
   the word "because" to appear in a caption.
9. Role Analysis can be supported by attire, tools, social position, professional
   context, holiday function, or visible responsibility across captions.

Caption groups:
{caption_group_text}
"""


def build_raw_video_prepare(
    sample_id: str,
    duration_sec: float,
    output_root: Path,
    device_preference: str = "auto",
) -> dict[str, Any]:
    chunk_duration = 1.0 if duration_sec < 1.0 else 30.0 if duration_sec > 120.0 else 12.0
    return {
        "video_key": "video_path",
        "partition_params": {
            "partition_mode": "FIXED",
            "chunk_duration_sec": chunk_duration,
            "min_segment_duration_sec": 0.1,
        },
        "sampling_params": {
            "sampling_mode": "UNIFORM",
            "num_frames": 4,
            "target_fps": None,
            "max_frames_per_segment": 4,
            "save_sample_frames": True,
            "frame_output_dir": str(output_root / "sample_frames" / sample_id),
            "overwrite_sample_frames": True,
        },
        "description_params": {
            "description_modes": ["FRAME_DESCRIPTION"],
            "model_name": "local_qwen_vlm",
            "vlm_model_path": QWEN3_VL_MODEL_PATH,
            "vlm_local_files_only": True,
            "vlm_device_preference": device_preference,
            "vlm_max_new_tokens": 96,
            "max_new_tokens": 96,
        },
        "caption_group_construction_params": {
            "caption_embedding_model_path": BGE_M3_MODEL_PATH,
            "embedding_device_preference": "cpu",
            "caption_group_size": 6,
        },
    }


def _row_task_mode(row: dict[str, Any]) -> str:
    generation = row.get("generation") if isinstance(row, dict) else None
    if isinstance(generation, dict):
        task_mode = str(generation.get("task_mode") or "").strip()
        if task_mode:
            return task_mode
    task_mode = str(row.get("task_mode") or "").strip() if isinstance(row, dict) else ""
    return task_mode or TASK_MODE_OFFICIAL_ORACLE


def _cached_artifact_matches_task_mode(row: dict[str, Any], task_mode: str) -> bool:
    return _row_task_mode(row) == task_mode


def _caption_group_ids_for_support_item(item: dict[str, Any]) -> list[str]:
    ids = []
    for key in ("caption_group_ids", "source_caption_group_ids"):
        for value in item.get(key) or []:
            value = str(value or "").strip()
            if value and value not in ids:
                ids.append(value)
    return ids


def format_videoespresso_task_cards() -> str:
    blocks = []
    for task in VIDEOESPRESSO_TASK_TAXONOMY:
        card = VIDEOESPRESSO_TASK_CARDS.get(task)
        if not card:
            raise ValueError(f"Missing VideoEspresso task card for {task!r}.")
        positive_cues = ", ".join(card["positive_cues"])
        blocks.append(
            "\n".join(
                [
                    f"Task: {task}",
                    f"when_to_use: {card['when_to_use']}",
                    f"avoid_when: {card['avoid_when']}",
                    f"positive_cues: {positive_cues}",
                    f"example_question: {card['example_question']}",
                ]
            )
        )
    return "\n\n".join(blocks)


def _task_prior_caption_text(caption_groups: list[dict[str, Any]]) -> str:
    captions = []
    for group in caption_groups:
        for frame in group.get("frames") or []:
            caption = str(frame.get("caption") or "").strip()
            if caption:
                captions.append(caption)
    return "\n".join(captions).casefold()


def _task_prior_caption_group_ids(caption_groups: list[dict[str, Any]]) -> list[str]:
    ids = []
    for group in caption_groups:
        group_id = str(group.get("caption_group_id") or "").strip()
        if group_id and group_id not in ids:
            ids.append(group_id)
    return ids


def _marker_count(text: str, markers: tuple[str, ...]) -> int:
    return sum(1 for marker in markers if marker.casefold() in text)


def _support_level_for_prior_score(score: float) -> str:
    if score >= 0.82:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"


def _caption_high_level_task_priors(
    caption_groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    text = _task_prior_caption_text(caption_groups)
    if not text:
        return []
    frame_count = sum(len(group.get("frames") or []) for group in caption_groups)
    group_ids = _task_prior_caption_group_ids(caption_groups)
    multi_caption_bonus = 0.12 if frame_count >= 2 else 0.0
    longer_group_bonus = 0.08 if frame_count >= 4 else 0.0

    causal_hits = _marker_count(text, CAUSAL_PRIOR_MARKERS)
    state_hits = _marker_count(text, CAUSAL_STATE_MARKERS)
    role_hits = _marker_count(text, ROLE_PRIOR_MARKERS)
    role_action_hits = _marker_count(text, ROLE_ACTION_MARKERS)
    influence_hits = _marker_count(text, INFLUENCE_PRIOR_MARKERS)
    theme_hits = _marker_count(text, THEME_PRIOR_MARKERS)
    preparation_hits = _marker_count(text, PREPARATION_PRIOR_MARKERS)
    procedure_order_hits = _marker_count(text, PROCEDURE_ORDER_MARKERS)

    scored: list[tuple[str, float, str]] = []
    causal_score = min(0.36, causal_hits * 0.11) + min(0.34, state_hits * 0.08)
    if state_hits >= 2:
        causal_score += 0.18
    if causal_hits >= 1 and state_hits >= 1:
        causal_score += 0.16
    causal_score += multi_caption_bonus + longer_group_bonus
    if causal_score >= 0.55:
        scored.append(
            (
                "Causal Analysis",
                min(causal_score, 0.96),
                "Captions expose visible state/reaction cues that can support a why/effect inference.",
            )
        )

    role_score = min(0.42, role_hits * 0.09) + min(0.24, role_action_hits * 0.08)
    if role_hits >= 1 and role_action_hits >= 1:
        role_score += 0.18
    if role_hits >= 2:
        role_score += 0.12
    role_score += multi_caption_bonus
    if role_score >= 0.55:
        scored.append(
            (
                "Role Analysis",
                min(role_score, 0.94),
                "Captions include role, attire, responsibility, or function cues tied to visible actions.",
            )
        )

    influence_score = min(0.42, influence_hits * 0.09)
    if influence_hits >= 2:
        influence_score += 0.18
    if influence_hits >= 1 and state_hits >= 1:
        influence_score += 0.12
    influence_score += multi_caption_bonus
    if influence_score >= 0.55:
        scored.append(
            (
                "Influence Analysis",
                min(influence_score, 0.9),
                "Captions show one visible actor, cue, or object shaping another response or state.",
            )
        )

    theme_score = min(0.46, theme_hits * 0.08)
    if theme_hits >= 2:
        theme_score += 0.18
    theme_score += multi_caption_bonus + longer_group_bonus
    if theme_score >= 0.55:
        scored.append(
            (
                "Theme Analysis",
                min(theme_score, 0.92),
                "Captions contain recurring motifs, text, signs, style, or atmosphere supporting a broader theme.",
            )
        )

    preparation_score = min(0.5, preparation_hits * 0.07)
    preparation_score += min(0.24, procedure_order_hits * 0.1)
    if preparation_hits >= 2 and procedure_order_hits >= 1:
        preparation_score += 0.16
    preparation_score += multi_caption_bonus + longer_group_bonus
    if preparation_score >= 0.55:
        scored.append(
            (
                "Preparation Steps",
                min(preparation_score, 0.95),
                "Captions show ordered setup, measuring, arranging, or ingredient-preparation actions.",
            )
        )

    priors = []
    for task, score, reason in sorted(
        scored,
        key=lambda item: (
            -(
                item[1]
                + min(
                    OFFICIAL_ALIGNMENT_PRIORITY.get(item[0], 0.0) / 100.0,
                    0.08,
                )
            ),
            item[0],
        ),
    ):
        priors.append(
            {
                "task": task,
                "support_level": _support_level_for_prior_score(score),
                "support_score": round(score, 3),
                "alignment_priority": OFFICIAL_ALIGNMENT_PRIORITY.get(task, 0.0),
                "caption_group_ids": group_ids,
                "reason": f"{TASK_SELECTION_SOURCE_CAPTION_HIGH_LEVEL_PRIOR}: {reason}",
            }
        )
    return priors


def _fallback_task_slots_from_caption_groups(
    caption_groups: list[dict[str, Any]],
    max_task_slots: int,
    failure_reason: str,
) -> dict[str, Any]:
    max_task_slots = max(1, int(max_task_slots))
    text = _task_prior_caption_text(caption_groups)
    group_ids = _task_prior_caption_group_ids(caption_groups)
    frame_count = sum(len(group.get("frames") or []) for group in caption_groups)
    scored: dict[str, tuple[float, str]] = {}

    for prior in _caption_high_level_task_priors(caption_groups):
        task = canonicalize_videoespresso_task(prior.get("task"))
        if not task:
            continue
        scored[task] = (
            float(prior.get("support_score") or 0.0),
            str(prior.get("reason") or "Caption high-level prior."),
        )

    multi_caption_bonus = 0.08 if frame_count >= 2 else 0.0
    for task, markers in CAPTION_FALLBACK_TASK_MARKERS.items():
        marker_hits = _marker_count(text, markers)
        if marker_hits <= 0:
            continue
        score = min(0.92, 0.4 + marker_hits * 0.12 + multi_caption_bonus)
        reason = (
            f"Caption evidence contains {marker_hits} visible cue(s) matching "
            f"the {task} task card."
        )
        current = scored.get(task)
        if current is None or score > current[0]:
            scored[task] = (score, reason)

    generic_candidates = (
        ("Event Dynamic", 0.58, "Multiple captions support visible state or event comparison."),
        ("Narrative Analysis", 0.55, "Multiple captions can support a bounded visible progression."),
        ("Contextual Analysis", 0.5, "Caption settings and objects support scene-context reasoning."),
        ("Situation Analysis", 0.46, "The caption group supports overall visible-situation synthesis."),
    )
    if frame_count >= 2:
        for task, score, reason in generic_candidates:
            scored.setdefault(task, (score, reason))

    ranked = sorted(
        scored.items(),
        key=lambda item: (
            -(item[1][0] + min(OFFICIAL_ALIGNMENT_PRIORITY.get(item[0], 0.0) / 100.0, 0.08)),
            item[0],
        ),
    )[:max_task_slots]
    if not ranked:
        raise ValueError(
            "Caption heuristic fallback could not select any task from Step1 captions."
        )
    predicted_tasks = [
        {
            "task": task,
            "support_level": _support_level_for_prior_score(score),
            "support_score": round(score, 3),
            "caption_group_ids": group_ids,
            "reason": (
                f"{TASK_SELECTION_SOURCE_CAPTION_HEURISTIC_FALLBACK}: {reason}"
            ),
        }
        for task, (score, reason) in ranked
    ]
    return {
        "task_slots": [item["task"] for item in predicted_tasks],
        "source": TASK_SELECTION_SOURCE_CAPTION_HEURISTIC_FALLBACK,
        "predicted_tasks": predicted_tasks,
        "fallback_reason": failure_reason,
    }


def _replaceable_task_index_for_high_level_prior(
    predicted_tasks: list[dict[str, Any]],
) -> int | None:
    replaceable = []
    for index, item in enumerate(predicted_tasks):
        task = canonicalize_videoespresso_task(item.get("task"))
        if task in VIDEOESPRESSO_HIGH_LEVEL_TASKS:
            continue
        if task not in HIGH_LEVEL_PRIOR_REPLACEABLE_TASKS:
            continue
        try:
            support_score = float(item.get("support_score", 0.0))
        except (TypeError, ValueError):
            support_score = 0.0
        support_level = str(item.get("support_level") or "").strip().lower()
        level_rank = {"high": 3, "medium": 2, "low": 1}.get(support_level, 0)
        replaceable.append((level_rank, support_score, -index, index))
    if not replaceable:
        return None
    return min(replaceable)[3]


def _merge_caption_high_level_priors(
    selection: dict[str, Any],
    caption_groups: list[dict[str, Any]],
    max_task_slots: int,
) -> dict[str, Any]:
    max_task_slots = max(1, int(max_task_slots))
    predicted_tasks = [
        dict(item)
        for item in selection.get("predicted_tasks") or []
        if isinstance(item, dict)
    ]
    if not predicted_tasks:
        return selection

    priors = _caption_high_level_task_priors(caption_groups)
    if not priors:
        return selection

    changed = False
    seen_tasks = {
        canonicalize_videoespresso_task(item.get("task"))
        for item in predicted_tasks
    }
    inserted_prior_count = 0
    for prior in priors:
        if inserted_prior_count >= 1:
            break
        task = prior["task"]
        if task in seen_tasks:
            continue
        if len(predicted_tasks) < max_task_slots:
            predicted_tasks.append(prior)
            seen_tasks.add(task)
            changed = True
            inserted_prior_count += 1
            continue
        replace_index = _replaceable_task_index_for_high_level_prior(predicted_tasks)
        if replace_index is None:
            continue
        replaced_task = canonicalize_videoespresso_task(
            predicted_tasks[replace_index].get("task")
        )
        predicted_tasks[replace_index] = prior
        seen_tasks.discard(replaced_task)
        seen_tasks.add(task)
        changed = True
        inserted_prior_count += 1

    if not changed:
        return selection

    task_slots = [
        canonicalize_videoespresso_task(item.get("task"))
        for item in predicted_tasks[:max_task_slots]
        if canonicalize_videoespresso_task(item.get("task"))
    ]
    source = str(selection.get("source") or "unknown")
    if TASK_SELECTION_SOURCE_CAPTION_HIGH_LEVEL_PRIOR not in source:
        source = f"{source}+{TASK_SELECTION_SOURCE_CAPTION_HIGH_LEVEL_PRIOR}"
    return {
        **selection,
        "task_slots": task_slots,
        "source": source,
        "predicted_tasks": predicted_tasks[:max_task_slots],
    }


def task_slots_from_step1_task_support(
    step1: dict[str, Any],
    max_task_slots: int = DEFAULT_PREDICTED_TASK_SLOTS,
) -> dict[str, Any] | None:
    support = step1.get("task_support") if isinstance(step1, dict) else None
    if not isinstance(support, dict):
        return None

    candidates: list[tuple[int, float, int, dict[str, Any]]] = []
    for source_priority, key in enumerate(("supported_tasks", "high_level_task_candidates")):
        for index, item in enumerate(support.get(key) or []):
            if not isinstance(item, dict):
                continue
            task = canonicalize_videoespresso_task(item.get("task"))
            if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                continue
            support_level = str(item.get("support_level") or "").strip().lower()
            level_rank = TASK_SUPPORT_LEVEL_RANK.get(support_level, 0)
            confidence = item.get("confidence", item.get("score", 0.0))
            try:
                confidence_score = float(confidence)
            except (TypeError, ValueError):
                confidence_score = 0.0
            candidates.append(
                (
                    level_rank,
                    confidence_score,
                    -(source_priority * 10000 + index),
                    {
                        "task": task,
                        "support_level": support_level or "unspecified",
                        "caption_group_ids": _caption_group_ids_for_support_item(item),
                        "reason": str(item.get("reason") or item.get("rationale") or "").strip(),
                    },
                )
            )

    if not candidates:
        return None

    predicted_tasks = []
    seen_tasks = set()
    for _level, _confidence, _tie_breaker, item in sorted(candidates, reverse=True):
        task = item["task"]
        if task in seen_tasks:
            continue
        seen_tasks.add(task)
        predicted_tasks.append(item)
        if len(predicted_tasks) >= max(1, max_task_slots):
            break

    if not predicted_tasks:
        return None
    return {
        "task_slots": [item["task"] for item in predicted_tasks],
        "source": "step1_task_support",
        "predicted_tasks": predicted_tasks,
    }


def _select_caption_groups_for_task_prediction(
    caption_groups: list[dict[str, Any]],
    max_caption_groups: int,
) -> list[dict[str, Any]]:
    if max_caption_groups <= 0 or len(caption_groups) <= max_caption_groups:
        return caption_groups
    scored = [
        (
            VideoEspressoQaGenerationFilteringOperation._caption_group_information_score(group),
            index,
            group,
        )
        for index, group in enumerate(caption_groups)
    ]
    selected_indices = {
        index
        for _score, index, _group in sorted(scored, key=lambda item: (-item[0], item[1]))[
            :max_caption_groups
        ]
    }
    return [group for index, group in enumerate(caption_groups) if index in selected_indices]


def _format_caption_groups_for_task_prediction(caption_groups: list[dict[str, Any]]) -> str:
    blocks = []
    for group in caption_groups:
        frames = []
        for frame in group.get("frames") or []:
            frames.append(
                "- caption_frame_id={frame_id}; timestamp_sec={timestamp}; caption={caption}".format(
                    frame_id=frame.get("caption_frame_id"),
                    timestamp=frame.get("timestamp_sec"),
                    caption=frame.get("caption") or "",
                )
            )
        blocks.append(
            "caption_group_id={group_id}\n{frames}".format(
                group_id=group.get("caption_group_id"),
                frames="\n".join(frames),
            )
        )
    return "\n\n".join(blocks)


def _validate_predicted_task_payload(
    payload: dict[str, Any],
    max_task_slots: int,
) -> dict[str, Any]:
    raw_tasks = payload.get("predicted_tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("DeepSeek task predictor returned no predicted_tasks.")
    predicted_tasks = []
    seen_tasks = set()
    for index, item in enumerate(raw_tasks, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Predicted task item {index} must be a dict.")
        task = canonicalize_videoespresso_task(item.get("task"))
        if task not in VIDEOESPRESSO_TASK_TAXONOMY:
            raise ValueError(f"Predicted task item {index} uses unknown task: {task!r}.")
        if task in seen_tasks:
            continue
        seen_tasks.add(task)
        support_level = str(item.get("support_level") or "").strip().lower()
        if support_level not in {"high", "medium", "low"}:
            raise ValueError(
                f"Predicted task item {index} has invalid support_level: {support_level!r}."
            )
        try:
            support_score = float(item.get("support_score", 0.0))
        except (TypeError, ValueError):
            support_score = 0.0
        predicted_tasks.append(
            {
                "task": task,
                "support_level": support_level,
                "support_score": support_score,
                "caption_group_ids": [
                    str(group_id)
                    for group_id in item.get("caption_group_ids") or []
                    if str(group_id)
                ],
                "reason": str(item.get("reason") or "").strip(),
            }
        )
        if len(predicted_tasks) >= max(1, max_task_slots):
            break

    if not predicted_tasks:
        raise ValueError("DeepSeek task predictor produced no valid VideoEspresso tasks.")
    return {
        "task_slots": [item["task"] for item in predicted_tasks],
        "source": "deepseek_caption_group_task_prediction",
        "predicted_tasks": predicted_tasks,
    }


def predict_task_slots_from_caption_groups(
    *,
    step1: dict[str, Any],
    max_task_slots: int = DEFAULT_PREDICTED_TASK_SLOTS,
    llm_config_path: str = DEEPSEEK_CONFIG_PATH,
    max_caption_groups: int = 4,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    task_prediction_json_retry_count: int = 1,
) -> dict[str, Any]:
    caption_groups = step1.get("caption_groups") or []
    if not isinstance(caption_groups, list) or not caption_groups:
        raise ValueError("predicted_task mode requires non-empty Step1 caption_groups.")
    selected_groups = _select_caption_groups_for_task_prediction(
        caption_groups,
        max_caption_groups=max_caption_groups,
    )
    prompt = VIDEOESPRESSO_TASK_PREDICTION_PROMPT.format(
        max_task_slots=max(1, max_task_slots),
        task_taxonomy=format_videoespresso_task_cards(),
        caption_group_text=_format_caption_groups_for_task_prediction(selected_groups),
    )
    config = load_openai_compatible_config(llm_config_path, require_complete=True)
    if config.model != "deepseek-v4-flash":
        raise ValueError("predicted_task mode requires llm_model=deepseek-v4-flash.")
    client = create_openai_compatible_client(config=config)
    last_error = ""
    retry_count = max(0, int(task_prediction_json_retry_count))
    for retry_index in range(retry_count + 1):
        current_prompt = prompt
        if last_error:
            current_prompt += (
                "\nPrevious output failed validation:\n"
                f"{last_error}\nRegenerate exactly one valid JSON object."
            )
        try:
            response = client.chat(
                messages=[{"role": "user", "content": current_prompt}],
                model=config.model,
                temperature=temperature,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = getattr(choice, "finish_reason", "")
            if not content.strip():
                raise ValueError(
                    "DeepSeek task predictor returned empty content; "
                    f"finish_reason={finish_reason!r}."
                )
            payload = parse_llm_json_payload(content)
            if not isinstance(payload, dict):
                raise ValueError("DeepSeek task predictor returned invalid JSON.")
            selection = _validate_predicted_task_payload(
                payload,
                max_task_slots=max_task_slots,
            )
            return _merge_caption_high_level_priors(
                selection,
                caption_groups=selected_groups,
                max_task_slots=max_task_slots,
            )
        except Exception as exc:
            last_error = str(exc)
            if retry_index >= retry_count:
                return _fallback_task_slots_from_caption_groups(
                    caption_groups=selected_groups,
                    max_task_slots=max_task_slots,
                    failure_reason=(
                        "DeepSeek task predictor failed after "
                        f"{retry_index + 1} attempt(s): {last_error}"
                    ),
                )
    raise RuntimeError("Unreachable task predictor retry state.")


def resolve_step2_task_selection(
    *,
    manifest_item: dict[str, Any],
    step1: dict[str, Any],
    task_mode: str,
    predicted_task_slots: int = DEFAULT_PREDICTED_TASK_SLOTS,
    max_caption_groups: int = 4,
) -> dict[str, Any]:
    if task_mode == TASK_MODE_OFFICIAL_ORACLE:
        official_task = canonicalize_videoespresso_task(manifest_item.get("official_task"))
        if official_task in VIDEOESPRESSO_TASK_TAXONOMY:
            return {
                "task_slots": [official_task],
                "source": "manifest_official_task",
                "predicted_tasks": [],
            }
        return {
            "task_slots": [],
            "source": "default_schedule_no_valid_official_task",
            "predicted_tasks": [],
        }
    if task_mode != TASK_MODE_PREDICTED_TASK:
        raise ValueError(f"Unknown task_mode: {task_mode!r}.")

    support_selection = task_slots_from_step1_task_support(
        step1,
        max_task_slots=predicted_task_slots,
    )
    if support_selection:
        return _merge_caption_high_level_priors(
            support_selection,
            caption_groups=step1.get("caption_groups") or [],
            max_task_slots=predicted_task_slots,
        )
    return predict_task_slots_from_caption_groups(
        step1=step1,
        max_task_slots=predicted_task_slots,
        max_caption_groups=max_caption_groups,
    )
def run_step1(
    manifest_item: dict[str, Any],
    output_root: Path,
    device_preference: str = "auto",
) -> dict[str, Any]:
    raw_video_prepare = build_raw_video_prepare(
        sample_id=str(manifest_item["sample_id"]),
        duration_sec=float(manifest_item.get("duration_sec") or 0.0),
        output_root=output_root,
        device_preference=device_preference,
    )
    op = SyntheticDataGenerationOperation(
        {
            "recipe": "videoespresso_reasoning_qa",
            "generator_prompt_version": "videoespresso-test10-step1-v1",
            "recipe_config": {"raw_video_prepare": raw_video_prepare},
        }
    )
    dataset = MultimodalDataset(
        ray.data.from_items(
            [
                {
                    "id": manifest_item["sample_id"],
                    "video_path": manifest_item["local_video_path"],
                }
            ]
        ),
        modalities=["video"],
    )
    rows = op.execute(dataset).dataset.take(1)
    if not rows:
        raise RuntimeError(f"Step1 produced no row for {manifest_item['sample_id']}")
    return rows[0]


def run_step2(
    manifest_item: dict[str, Any],
    step1: dict[str, Any],
    task_mode: str = TASK_MODE_OFFICIAL_ORACLE,
    predicted_task_slots: int = DEFAULT_PREDICTED_TASK_SLOTS,
) -> dict[str, Any]:
    params = {
        "llm_config_path": DEEPSEEK_CONFIG_PATH,
        "qa_per_caption_group": 3,
        "qa_candidate_multiplier": 2,
        "max_caption_groups": 4,
        "global_reasoning_ratio": 0.4,
        "global_min_frames": 3,
        "global_min_reasoning_steps": 3,
        "global_max_reasoning_steps": 5,
        "global_min_answer_words": 45,
        "global_max_answer_words": 160,
        "temperature": 0.0,
        "max_tokens": 16384,
    }
    task_selection = resolve_step2_task_selection(
        manifest_item=manifest_item,
        step1=step1,
        task_mode=task_mode,
        predicted_task_slots=predicted_task_slots,
        max_caption_groups=int(params["max_caption_groups"]),
    )
    if task_selection["task_slots"]:
        params["required_task_slots"] = task_selection["task_slots"]
    op = VideoEspressoQaGenerationFilteringOperation(params)
    video = step1.get("video") or {}
    result = op.annotate(
        caption_groups=step1.get("caption_groups") or [],
        video_id=video.get("id") or manifest_item["sample_id"],
        video_path=video.get("path") or manifest_item["local_video_path"],
    )
    generation = result.setdefault("generation", {})
    generation["task_mode"] = task_mode
    generation["task_selection_source"] = task_selection["source"]
    generation["required_task_slots"] = task_selection["task_slots"]
    if task_mode == TASK_MODE_PREDICTED_TASK:
        generation["predicted_task_slots"] = task_selection["task_slots"]
        generation["predicted_tasks"] = task_selection.get("predicted_tasks") or []
        fallback_reason = str(task_selection.get("fallback_reason") or "").strip()
        if fallback_reason:
            generation["task_selection_fallback_reason"] = fallback_reason
    return result


def run_step3(step2: dict[str, Any], device_preference: str = "auto") -> dict[str, Any]:
    op = VideoEspressoMultimodalCotEvidenceAnnotationOperation(
        {
            "llm_config_path": DEEPSEEK_CONFIG_PATH,
            "grounding_dino_model_path": GROUNDING_DINO_MODEL_PATH,
            "clip_model_path": CLIP_VIT_B32_MODEL_PATH,
            "temporal_embedding_model_path": BGE_M3_MODEL_PATH,
            "device_preference": device_preference,
            "temperature": 0.0,
            "max_tokens": 8192,
            "max_selected_captions": 4,
            "max_key_items": 6,
            "max_boxes_per_item": 3,
            "require_all_source_frames_in_cot": True,
        }
    )
    return op.annotate(dict(step2))


def run_step4(step3: dict[str, Any]) -> dict[str, Any]:
    return VideoEspressoQualityCleaningOperation(
        {
            "reject_issue_codes": [
                "shallow_question",
                "missing_spatial_grounding",
            ],
        }
    ).clean(dict(step3))


def score(row: dict[str, Any]) -> dict[str, Any]:
    return VideoEspressoQualityScoringOperation(
        {
            "input_stage": "auto",
            "caption_copy_threshold": 0.86,
            "clip_min_score": 0.2,
            "temporal_min_score": 0.45,
        }
    ).score(dict(row))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def cleanup_runtime() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

from __future__ import annotations

from typing import Any, Optional

from .video_multimodal_cot_annotation_operation import (
    MULTIMODAL_COT_COMPACT_SCHEMA_VERSION,
    VideoMultimodalCotAnnotationOperation,
)
from ...core.dataset import MultimodalDataset
from ...utils.video_ops_utils import unique_preserve_order


VIDEOESPRESSO_MULTIMODAL_COT_EVIDENCE_SCHEMA_VERSION = (
    "videoespresso_multimodal_cot_compact_v2"
)

BROAD_REGION_KEY_ITEM_PHRASES = {
    "background",
    "building exterior",
    "building exteriors",
    "canyon",
    "canyons",
    "cliff",
    "cliffs",
    "environment",
    "gorge",
    "gorges",
    "ground",
    "kitchen",
    "kitchens",
    "landscape",
    "landscapes",
    "office",
    "offices",
    "overcast sky",
    "road",
    "road environment",
    "roads",
    "room",
    "rooms",
    "scene",
    "sidewalk",
    "sidewalks",
    "sky",
    "skies",
    "street",
    "street scene",
    "streets",
    "surroundings",
    "wall",
    "walls",
}

VIDEOESPRESSO_CAPTION_GROUP_MULTIMODAL_COT_PROMPT = """
You are annotating VideoEspresso multimodal chain-of-thought evidence.

Follow the VideoEspresso 3.4 annotation flow using only the supplied QA item
and caption-group frames:
1. Select the caption frames most relevant to answering the question.
2. Extract key visible object items from those selected caption frames.
3. Organize the selected captions and key items into natural-language evidence.

Do not add outside knowledge. Do not cite caption_frame_id values that are not
listed. The pipeline assigns core_frame_id values after validation; you must
select caption_frame_id values only.
Use box-localizable key_items only: people, visible objects, body parts,
object parts, visible text, logos, signs, symbols, vehicles, food, tools, or
concrete object groups.
Do not use scenes, actions, states, relations, events, or abstract nouns as
phrases; for example avoid street scene, activity, stillness, smile, surprise,
interaction, movement.
Do not use broad background regions as phrases; for example avoid street,
streets, road, sky, overcast sky, cliff, cliffs, canyon, room, kitchen, wall,
environment, or scene.
If the reasoning depends on an expression/action/state/relation, ground the
visible actor, body part, object, object part, text, sign, logo, or symbol
instead and explain the state/relation in reason/evidence.
Remove state/action modifiers from phrases: use "character", not
"sleeping character"; use "Rabbids", not "shocked Rabbids".
{retry_feedback}

Return exactly one JSON object:
{{
  "selected_core_captions": [
    {{
      "caption_frame_id": "caption_frame_000001",
      "caption": "A woman looks surprised.",
      "reason": "This caption shows the earlier visual state."
    }}
  ],
  "key_items": [
    {{
      "phrase": "woman",
      "caption_frame_ids": ["caption_frame_000001"],
      "reason": "The expression change is visible on the woman."
    }}
  ],
  "evidence": "The woman's expression changes from surprise to a smile."
}}

Rules:
1. selected_core_captions must contain 1 to {max_selected_captions} items.
2. selected_core_captions[].caption_frame_id must be selected from candidate
   caption-group frames.
3. key_items must contain 1 to {max_key_items} box-localizable noun phrases.
4. key_items[].phrase must be a concrete visible entity/part/text/symbol, not
   a scene/action/state/relation/abstract noun or an entity phrase with
   state/action modifiers, and not a broad background region.
5. key_items[].caption_frame_ids must be selected only from
   selected_core_captions[].caption_frame_id.
6. evidence must be a short grounded sentence that helps answer the question.
7. selected_core_captions must include every required supporting caption_frame_id
   listed below when that list is not "none".

Question: {question}
Answer: {answer}
Task: {task}
Reasoning steps:
{reasoning_steps}
Existing evidence summary: {evidence_summary}
Required supporting caption_frame_ids: {required_caption_frame_ids}

Candidate caption-group frames:
{frame_text}
"""


class VideoEspressoMultimodalCotEvidenceAnnotationOperation(
    VideoMultimodalCotAnnotationOperation
):
    """QA-conditioned VideoEspresso CoT evidence annotation from caption groups."""

    PARAMS_SCHEMA = {
        **VideoMultimodalCotAnnotationOperation.PARAMS_SCHEMA,
        "description": "VideoEspresso QA-conditioned multimodal CoT evidence annotation",
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        params = dict(params or {})
        params.setdefault(
            "compact_schema_version",
            VIDEOESPRESSO_MULTIMODAL_COT_EVIDENCE_SCHEMA_VERSION,
        )
        super().__init__(params)
        self.caption_groups_key = params.get("caption_groups_key", "caption_groups")

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        ray_map_kwargs = self._ray_map_kwargs()
        if ray_map_kwargs:
            return MultimodalDataset(
                dataset.dataset.map(lambda row: self.annotate(dict(row)), **ray_map_kwargs),
                dataset.modalities,
                dataset.validation_config,
                **dataset.kwargs,
            )
        return dataset.map(lambda row: self.annotate(dict(row)))

    def annotate(self, row: dict[str, Any]) -> dict[str, Any]:
        qa_items = row.get(self.qa_items_key) or []
        if not isinstance(qa_items, list) or not qa_items:
            raise ValueError("VideoEspresso Step 3 requires non-empty qa_items.")
        caption_groups = self._validate_caption_groups(row.get(self.caption_groups_key) or [])
        groups_by_id = {group["caption_group_id"]: group for group in caption_groups}

        core_id_by_caption_frame_id: dict[str, str] = {}
        next_core_index = 1
        annotated_items = []
        spatial_count = 0
        temporal_count = 0
        for qa_item in qa_items:
            normalized_qa = self._validate_caption_group_qa_item(qa_item, groups_by_id)
            caption_group = groups_by_id[normalized_qa["source_caption_group_id"]]
            self._seed_core_ids_from_step2_evidence(
                qa_item=normalized_qa,
                caption_group=caption_group,
                core_id_by_caption_frame_id=core_id_by_caption_frame_id,
            )
            next_core_index = self._next_core_index(core_id_by_caption_frame_id)
            text_evidence = self._extract_valid_caption_group_evidence(
                qa_item=normalized_qa,
                caption_group=caption_group,
                core_id_by_caption_frame_id=core_id_by_caption_frame_id,
                next_core_index=next_core_index,
            )
            next_core_index = self._next_core_index(core_id_by_caption_frame_id)
            evidence_frames = self._evidence_frames_from_text_evidence(text_evidence, caption_group)
            source_core_frame_ids = [
                item["core_frame_id"]
                for item in text_evidence["selected_core_captions"]
            ]
            normalized_item = {
                **normalized_qa,
                "source_core_frame_ids": source_core_frame_ids,
                "evidence_frames": evidence_frames,
            }
            spatial_annotations = self._build_spatial_annotations(
                text_evidence=text_evidence,
                evidence_frames=evidence_frames,
            )
            temporal_annotations = self._retrieve_temporal_matches(
                selected_core_captions=text_evidence["selected_core_captions"],
                evidence_frames=evidence_frames,
            )
            spatial_count += len(spatial_annotations)
            temporal_count += len(temporal_annotations)
            annotated_items.append(
                {
                    **normalized_item,
                    "multimodal_cot": {
                        "text_evidence": text_evidence,
                        "spatial_annotations": spatial_annotations,
                        "temporal_annotations": temporal_annotations,
                    },
                }
            )

        compact = {
            "schema_version": self.compact_schema_version,
            "video": dict(row.get("video") or {}),
            "generation": {
                **dict(row.get("generation") or {}),
                "multimodal_cot_model": self.llm_model,
                "grounding_dino_model_path": self.grounding_dino_model_path,
                "clip_model_path": self.clip_model_path,
                "temporal_embedding_model_path": self.temporal_embedding_model_path,
                "generator_prompt_version": str(self.generator_prompt_version or ""),
            },
            "counts": {
                **dict(row.get("counts") or {}),
                "qa_items": len(annotated_items),
                "core_frames": len(core_id_by_caption_frame_id),
                "multimodal_cot_items": len(annotated_items),
                "spatial_annotations": spatial_count,
                "temporal_annotations": temporal_count,
            },
            "qa_items": annotated_items,
        }
        self._validate_compact_schema(compact)
        return compact

    def _extract_valid_caption_group_evidence(
        self,
        qa_item: dict[str, Any],
        caption_group: dict[str, Any],
        core_id_by_caption_frame_id: dict[str, str],
        next_core_index: int,
    ) -> dict[str, Any]:
        retry_error = ""
        last_error: ValueError | None = None
        for _attempt in range(self.max_cot_generation_attempts):
            prompt_item = {
                **qa_item,
                "caption_group_frames": caption_group["frames"],
            }
            if retry_error:
                prompt_item["_retry_error"] = retry_error
            payload = self._call_deepseek_cot_extractor(prompt_item)
            try:
                return self._validate_caption_group_cot_payload(
                    payload=payload,
                    qa_item=qa_item,
                    caption_group=caption_group,
                    core_id_by_caption_frame_id=core_id_by_caption_frame_id,
                    next_core_index=next_core_index,
                )
            except ValueError as exc:
                last_error = exc
                retry_error = str(exc)
        raise ValueError(
            "DeepSeek multimodal CoT annotator failed validation after "
            f"{self.max_cot_generation_attempts} attempt(s): {last_error}"
        )

    def _validate_caption_group_cot_payload(
        self,
        payload: dict[str, Any],
        qa_item: dict[str, Any],
        caption_group: dict[str, Any],
        core_id_by_caption_frame_id: dict[str, str],
        next_core_index: int,
    ) -> dict[str, Any]:
        frames_by_caption_id = {
            frame["caption_frame_id"]: frame
            for frame in caption_group["frames"]
        }
        selected_raw = payload.get("selected_core_captions")
        if not isinstance(selected_raw, list) or not selected_raw:
            raise ValueError("DeepSeek multimodal CoT payload requires selected_core_captions.")
        effective_max_selected_captions = self._effective_max_selected_captions(qa_item)
        if len(selected_raw) > effective_max_selected_captions:
            raise ValueError(
                "DeepSeek multimodal CoT payload selected too many captions: "
                f"{len(selected_raw)} > {effective_max_selected_captions}."
            )

        candidate_core_id_by_caption_frame_id = dict(core_id_by_caption_frame_id)
        candidate_next_core_index = next_core_index
        selected_core_captions = []
        selected_caption_ids = []
        for raw_item in selected_raw:
            if not isinstance(raw_item, dict):
                raise ValueError("selected_core_captions items must be dicts.")
            caption_frame_id = str(raw_item.get("caption_frame_id") or "").strip()
            if caption_frame_id not in frames_by_caption_id:
                raise ValueError(
                    "DeepSeek multimodal CoT payload references unknown "
                    f"caption_frame_id: {caption_frame_id!r}"
            )
            frame = frames_by_caption_id[caption_frame_id]
            if caption_frame_id not in candidate_core_id_by_caption_frame_id:
                used_core_ids = set(candidate_core_id_by_caption_frame_id.values())
                core_frame_id = self._core_frame_id_for_caption_frame_id(caption_frame_id)
                if core_frame_id in used_core_ids:
                    core_frame_id = self._next_available_core_frame_id(
                        used_core_ids,
                        candidate_next_core_index,
                    )
                candidate_core_id_by_caption_frame_id[caption_frame_id] = core_frame_id
                candidate_next_core_index = self._next_core_index(
                    candidate_core_id_by_caption_frame_id
                )
            core_frame_id = candidate_core_id_by_caption_frame_id[caption_frame_id]
            selected_caption_ids.append(caption_frame_id)
            selected_core_captions.append(
                {
                    "caption_frame_id": caption_frame_id,
                    "core_frame_id": core_frame_id,
                    "caption": str(raw_item.get("caption") or frame.get("caption") or "").strip(),
                    "reason": str(raw_item.get("reason") or "").strip(),
                }
            )
        required_caption_frame_ids = self._required_caption_frame_ids_from_qa_item(qa_item)
        missing_required_ids = [
            caption_frame_id
            for caption_frame_id in required_caption_frame_ids
            if caption_frame_id not in selected_caption_ids
        ]
        if missing_required_ids:
            raise ValueError(
                "DeepSeek multimodal CoT selected_core_captions must cover "
                "supporting_caption_frame_ids: "
                f"{missing_required_ids}"
            )

        key_items_raw = payload.get("key_items")
        if not isinstance(key_items_raw, list) or not key_items_raw:
            raise ValueError("DeepSeek multimodal CoT payload requires key_items.")
        if len(key_items_raw) > self.max_key_items:
            raise ValueError(
                "DeepSeek multimodal CoT payload selected too many key items: "
                f"{len(key_items_raw)} > {self.max_key_items}."
            )
        selected_caption_id_set = set(selected_caption_ids)
        key_items = []
        non_localizable_phrases = []
        for raw_item in key_items_raw:
            if not isinstance(raw_item, dict):
                raise ValueError("key_items items must be dicts.")
            phrase = str(raw_item.get("phrase") or "").strip()
            if not phrase:
                raise ValueError("key_items item is missing phrase.")
            if self._is_abstract_key_item_phrase(phrase):
                non_localizable_phrases.append(phrase)
            raw_caption_ids = raw_item.get("caption_frame_ids")
            if raw_caption_ids is None:
                raw_caption_ids = raw_item.get("core_frame_ids") or []
            caption_frame_ids = unique_preserve_order(
                str(frame_id).strip()
                for frame_id in raw_caption_ids
                if str(frame_id).strip()
            )
            if not caption_frame_ids:
                raise ValueError(f"key_items item {phrase!r} is missing caption_frame_ids.")
            unknown_ids = [
                caption_frame_id
                for caption_frame_id in caption_frame_ids
                if caption_frame_id not in selected_caption_id_set
            ]
            if unknown_ids:
                raise ValueError(
                    f"key_items item {phrase!r} references unselected caption_frame_ids: "
                    f"{unknown_ids}"
                )
            key_items.append(
                {
                    "phrase": phrase,
                    "caption_frame_ids": caption_frame_ids,
                    "core_frame_ids": [
                        candidate_core_id_by_caption_frame_id[caption_frame_id]
                        for caption_frame_id in caption_frame_ids
                    ],
                    "reason": str(raw_item.get("reason") or "").strip(),
                }
            )
        if non_localizable_phrases:
            raise ValueError(
                "DeepSeek multimodal CoT payload contains non-localizable key_items: "
                f"{sorted(set(non_localizable_phrases))}. Use only people, visible "
                "objects, body parts, object parts, visible text, logos, signs, "
                "or symbols."
            )
        evidence = str(payload.get("evidence") or "").strip()
        if not evidence:
            raise ValueError("DeepSeek multimodal CoT payload requires evidence.")
        core_id_by_caption_frame_id.update(candidate_core_id_by_caption_frame_id)
        return {
            "selected_core_captions": selected_core_captions,
            "key_items": key_items,
            "evidence": evidence,
        }

    @staticmethod
    def _required_caption_frame_ids_from_qa_item(qa_item: dict[str, Any]) -> list[str]:
        caption_frame_ids = []
        for frame in qa_item.get("evidence_frames") or []:
            if not isinstance(frame, dict):
                continue
            caption_frame_id = str(frame.get("caption_frame_id") or "").strip()
            if caption_frame_id:
                caption_frame_ids.append(caption_frame_id)
        return unique_preserve_order(caption_frame_ids)

    def _effective_max_selected_captions(self, qa_item: dict[str, Any]) -> int:
        return max(
            self.max_selected_captions,
            len(self._required_caption_frame_ids_from_qa_item(qa_item)),
        )

    @staticmethod
    def _core_frame_id_for_caption_frame_id(caption_frame_id: str) -> str:
        suffix = str(caption_frame_id or "").rsplit("_", 1)[-1]
        if suffix.isdigit():
            return f"core_{int(suffix):06d}"
        digits = "".join(char for char in str(caption_frame_id or "") if char.isdigit())
        if digits:
            return f"core_{int(digits):06d}"
        raise ValueError("caption_frame_id cannot be converted to core_frame_id.")

    @staticmethod
    def _next_available_core_frame_id(used_core_ids: set[str], start_index: int) -> str:
        index = max(1, int(start_index))
        while True:
            candidate = f"core_{index:06d}"
            if candidate not in used_core_ids:
                return candidate
            index += 1

    @staticmethod
    def _seed_core_ids_from_step2_evidence(
        qa_item: dict[str, Any],
        caption_group: dict[str, Any],
        core_id_by_caption_frame_id: dict[str, str],
    ) -> None:
        valid_caption_ids = {
            frame["caption_frame_id"]
            for frame in caption_group.get("frames") or []
        }
        for frame in qa_item.get("evidence_frames") or []:
            if not isinstance(frame, dict):
                continue
            caption_frame_id = str(frame.get("caption_frame_id") or "").strip()
            core_frame_id = str(frame.get("core_frame_id") or "").strip()
            if not caption_frame_id or not core_frame_id:
                continue
            if caption_frame_id not in valid_caption_ids:
                raise ValueError(
                    "Step 2 evidence frame references unknown caption_frame_id: "
                    f"{caption_frame_id!r}."
                )
            existing_core_frame_id = core_id_by_caption_frame_id.get(caption_frame_id)
            if existing_core_frame_id and existing_core_frame_id != core_frame_id:
                raise ValueError(
                    "Conflicting core_frame_id for caption_frame_id "
                    f"{caption_frame_id!r}: {existing_core_frame_id!r} vs "
                    f"{core_frame_id!r}."
                )
            core_id_by_caption_frame_id[caption_frame_id] = core_frame_id

    @staticmethod
    def _validate_caption_groups(caption_groups: Any) -> list[dict[str, Any]]:
        if not isinstance(caption_groups, list) or not caption_groups:
            raise ValueError("VideoEspresso Step 3 requires non-empty caption_groups.")
        normalized = []
        for group in caption_groups:
            if not isinstance(group, dict):
                raise ValueError("Each Step 3 caption group must be a dict.")
            group_id = str(group.get("caption_group_id") or "").strip()
            frames = group.get("frames")
            if not group_id:
                raise ValueError("Step 3 caption group is missing caption_group_id.")
            if not isinstance(frames, list) or not frames:
                raise ValueError(f"Step 3 caption group {group_id} requires non-empty frames.")
            normalized_frames = []
            for frame in frames:
                caption_frame_id = str(frame.get("caption_frame_id") or "").strip()
                caption = str(frame.get("caption") or "").strip()
                frame_path = str(frame.get("frame_path") or "").strip()
                if not caption_frame_id:
                    raise ValueError(f"Step 3 caption group {group_id} has frame missing caption_frame_id.")
                if not caption:
                    raise ValueError(f"Step 3 caption frame {caption_frame_id} is missing caption.")
                if not frame_path:
                    raise ValueError(f"Step 3 caption frame {caption_frame_id} is missing frame_path.")
                normalized_frames.append(
                    {
                        **dict(frame),
                        "caption_frame_id": caption_frame_id,
                        "caption": caption,
                        "frame_path": frame_path,
                    }
                )
            normalized.append({"caption_group_id": group_id, "frames": normalized_frames})
        return normalized

    @staticmethod
    def _validate_caption_group_qa_item(
        qa_item: Any,
        groups_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if not isinstance(qa_item, dict):
            raise ValueError("Each VideoEspresso Step 3 qa_item must be a dict.")
        required_fields = (
            "id",
            "question",
            "answer",
            "source_caption_group_id",
        )
        missing_fields = [field for field in required_fields if not qa_item.get(field)]
        if missing_fields:
            raise ValueError(
                f"VideoEspresso Step 3 qa_item is missing fields: {missing_fields}"
            )
        group_id = str(qa_item.get("source_caption_group_id") or "").strip()
        if group_id not in groups_by_id:
            raise ValueError(
                f"VideoEspresso Step 3 qa_item {qa_item.get('id')!r} references "
                f"unknown source_caption_group_id: {group_id!r}."
            )
        return {**dict(qa_item), "source_caption_group_id": group_id}

    @staticmethod
    def _evidence_frames_from_text_evidence(
        text_evidence: dict[str, Any],
        caption_group: dict[str, Any],
    ) -> list[dict[str, Any]]:
        frames_by_caption_id = {
            frame["caption_frame_id"]: frame
            for frame in caption_group["frames"]
        }
        evidence_frames = []
        for selected in text_evidence["selected_core_captions"]:
            frame = frames_by_caption_id[selected["caption_frame_id"]]
            evidence_frames.append(
                {
                    "core_frame_id": selected["core_frame_id"],
                    "caption_frame_id": selected["caption_frame_id"],
                    "source_sample_id": str(frame.get("source_sample_id") or ""),
                    "segment_id": str(frame.get("segment_id") or ""),
                    "frame_path": str(frame.get("frame_path") or ""),
                    "timestamp_sec": frame.get("timestamp_sec"),
                    "frame_index": frame.get("frame_index"),
                    "caption": str(frame.get("caption") or ""),
                }
            )
        return evidence_frames

    @staticmethod
    def _next_core_index(core_id_by_caption_frame_id: dict[str, str]) -> int:
        max_index = 0
        for core_frame_id in core_id_by_caption_frame_id.values():
            try:
                max_index = max(max_index, int(str(core_frame_id).split("_")[-1]))
            except ValueError:
                continue
        return max_index + 1

    def _format_cot_prompt(self, qa_item: dict[str, Any]) -> str:
        caption_group_frames = qa_item.get("caption_group_frames")
        if not caption_group_frames:
            return super()._format_cot_prompt(qa_item)
        frame_text = "\n".join(
            (
                f"- caption_frame_id={frame.get('caption_frame_id')}; "
                f"timestamp_sec={frame.get('timestamp_sec')}; "
                f"frame_index={frame.get('frame_index')}; "
                f"caption={frame.get('caption') or ''}"
            )
            for frame in caption_group_frames
        )
        reasoning_steps = "\n".join(f"- {step}" for step in qa_item.get("reasoning_steps") or [])
        required_caption_frame_ids = self._required_caption_frame_ids_from_qa_item(qa_item)
        return VIDEOESPRESSO_CAPTION_GROUP_MULTIMODAL_COT_PROMPT.format(
            max_selected_captions=self._effective_max_selected_captions(qa_item),
            max_key_items=self.max_key_items,
            retry_feedback=self._format_retry_feedback(qa_item.get("_retry_error")),
            question=qa_item.get("question") or "",
            answer=qa_item.get("answer") or "",
            task=qa_item.get("task") or "",
            reasoning_steps=reasoning_steps,
            evidence_summary=qa_item.get("evidence_summary") or "",
            required_caption_frame_ids=(
                ", ".join(required_caption_frame_ids)
                if required_caption_frame_ids
                else "none"
            ),
            frame_text=frame_text,
        )

    @staticmethod
    def _is_abstract_key_item_phrase(phrase: str) -> bool:
        normalized = " ".join(phrase.lower().replace("-", " ").split())
        singular = normalized[:-1] if normalized.endswith("s") else normalized
        return (
            VideoMultimodalCotAnnotationOperation._is_abstract_key_item_phrase(phrase)
            or normalized in BROAD_REGION_KEY_ITEM_PHRASES
            or singular in BROAD_REGION_KEY_ITEM_PHRASES
        )


__all__ = [
    "MULTIMODAL_COT_COMPACT_SCHEMA_VERSION",
    "BROAD_REGION_KEY_ITEM_PHRASES",
    "VIDEOESPRESSO_CAPTION_GROUP_MULTIMODAL_COT_PROMPT",
    "VIDEOESPRESSO_MULTIMODAL_COT_EVIDENCE_SCHEMA_VERSION",
    "VideoEspressoMultimodalCotEvidenceAnnotationOperation",
]

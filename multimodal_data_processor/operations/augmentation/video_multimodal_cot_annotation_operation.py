from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from .video_augmentation_operator import VideoAugmentationOperation
from .video_core_frame_selection_operation import DEFAULT_DEEPSEEK_CONFIG_PATH
from .video_qae_materialization_operation import parse_llm_json_payload
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.device import is_cuda_device, is_npu_device, resolve_torch_device
from ...utils.llm_api_config import (
    OpenAICompatibleConfig,
    create_openai_compatible_client,
    load_openai_compatible_config,
)
from ...utils.video_ops_utils import unique_preserve_order


DEFAULT_GROUNDING_DINO_MODEL_PATH = "/data/wenjt/vid-ops/model/grounding-dino-base"
DEFAULT_CLIP_VIT_B32_MODEL_PATH = "/data/wenjt/vid-ops/model/clip-vit-base-patch32"
DEFAULT_STEP3_BGE_M3_MODEL_PATH = "/data/wenjt/vid-ops/model/bge-m3"
MULTIMODAL_COT_COMPACT_SCHEMA_VERSION = "videoespresso_multimodal_cot_compact_v1"
ABSTRACT_KEY_ITEM_PHRASES = {
    "action",
    "activity",
    "attitude",
    "behavior",
    "background",
    "change",
    "contrast",
    "emotion",
    "expression",
    "feeling",
    "gaze",
    "interaction",
    "relationship",
    "relation",
    "look",
    "laughter",
    "mood",
    "movement",
    "scene",
    "reaction",
    "reason",
    "response",
    "state",
    "situation",
    "smile",
    "smiling",
    "sleeping",
    "shocked",
    "stillness",
    "surprise",
    "surprised",
    "tone",
    "transition",
}


VIDEOESPRESSO_MULTIMODAL_COT_PROMPT = """
You are annotating VideoEspresso multimodal chain-of-thought evidence.

Follow the VideoEspresso 3.4 annotation flow using only the supplied QA item
and frame captions:
1. Select the core-frame captions most relevant to answering the question.
2. Extract key visible object items from those selected captions.
3. Organize the selected captions and key items into natural-language evidence.

Do not add outside knowledge. Do not cite frame ids that are not listed.
selected_core_captions must cover every source_core_frame_id listed below.
Use box-localizable key_items only: people, visible objects, body parts, object parts, visible text, logos, signs, symbols, vehicles, food, tools, or concrete object groups.
Do not use scenes, actions, states, relations, events, or abstract nouns as phrases;
for example avoid street scene, activity, stillness, smile, surprise, interaction, movement.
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
      "core_frame_id": "core_000001",
      "caption": "A woman looks surprised.",
      "reason": "This frame shows the earlier visual state."
    }}
  ],
  "key_items": [
    {{
      "phrase": "woman",
      "core_frame_ids": ["core_000001"],
      "reason": "The expression change is visible on the woman."
    }}
  ],
  "evidence": "The woman's expression changes from surprise to a smile."
}}

Rules:
1. selected_core_captions must contain 1 to {max_selected_captions} items.
2. key_items must contain 1 to {max_key_items} box-localizable noun phrases.
3. key_items[].phrase must be a concrete visible entity/part/text/symbol, not a scene/action/state/relation/abstract noun or an entity phrase with state/action modifiers.
4. core_frame_ids must be selected only from the candidate evidence frames.
5. evidence must be a short grounded sentence that helps answer the question.
6. selected_core_captions[].core_frame_id must include every source_core_frame_id.

Question: {question}
Answer: {answer}
Task: {task}
Source core frame ids: {source_core_frame_ids}
Reasoning steps:
{reasoning_steps}
Existing evidence summary: {evidence_summary}

Candidate evidence frames:
{frame_text}
"""


class VideoMultimodalCotAnnotationOperation(VideoAugmentationOperation):
    """Annotate VideoEspresso Step 3 text, spatial, and temporal CoT evidence."""

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "VideoEspresso Step 3 multimodal CoT annotation",
        "params": {
            "qa_items_key": {"type": "string", "required": False, "default": "qa_items"},
            "compact_schema_version": {
                "type": "string",
                "required": False,
                "default": MULTIMODAL_COT_COMPACT_SCHEMA_VERSION,
            },
            "generator_prompt_version": {"type": "string", "required": False, "default": ""},
            "llm_config_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_DEEPSEEK_CONFIG_PATH,
            },
            "llm_base_url": {"type": "string", "required": False, "default": None},
            "llm_api_key": {"type": "string", "required": False, "default": None},
            "llm_model": {"type": "string", "required": False, "default": None},
            "temperature": {"type": "number", "required": False, "default": 0.0},
            "max_tokens": {"type": "integer", "required": False, "default": 1600},
            "grounding_dino_model_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_GROUNDING_DINO_MODEL_PATH,
            },
            "clip_model_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_CLIP_VIT_B32_MODEL_PATH,
            },
            "temporal_embedding_model_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_STEP3_BGE_M3_MODEL_PATH,
            },
            "device_preference": {"type": "string", "required": False, "default": "auto"},
            "ray_num_gpus": {"type": "number", "required": False, "default": None},
            "ray_num_npus": {"type": "number", "required": False, "default": None},
            "grounding_threshold": {"type": "number", "required": False, "default": 0.25},
            "grounding_text_threshold": {"type": "number", "required": False, "default": 0.25},
            "clip_min_score": {"type": "number", "required": False, "default": 0.2},
            "max_selected_captions": {"type": "integer", "required": False, "default": 4},
            "max_key_items": {"type": "integer", "required": False, "default": 6},
            "max_cot_generation_attempts": {
                "type": "integer",
                "required": False,
                "default": 3,
            },
            "max_boxes_per_item": {"type": "integer", "required": False, "default": 3},
            "embedding_max_length": {"type": "integer", "required": False, "default": 512},
            "require_all_source_frames_in_cot": {
                "type": "boolean",
                "required": False,
                "default": True,
            },
        },
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        super().__init__(params)
        self.qa_items_key = self.params.get("qa_items_key", "qa_items")
        self.compact_schema_version = self.params.get(
            "compact_schema_version",
            MULTIMODAL_COT_COMPACT_SCHEMA_VERSION,
        )
        self.generator_prompt_version = self.params.get("generator_prompt_version", "")
        self.llm_config_path = str(
            self.params.get("llm_config_path") or DEFAULT_DEEPSEEK_CONFIG_PATH
        )
        self.llm_base_url = self.params.get("llm_base_url")
        self.llm_api_key = self.params.get("llm_api_key")
        self.llm_model = self.params.get("llm_model")
        self.temperature = float(self.params.get("temperature", 0.0))
        self.max_tokens = int(self.params.get("max_tokens", 1600))
        self.grounding_dino_model_path = str(
            self.params.get("grounding_dino_model_path") or DEFAULT_GROUNDING_DINO_MODEL_PATH
        )
        self.clip_model_path = str(
            self.params.get("clip_model_path") or DEFAULT_CLIP_VIT_B32_MODEL_PATH
        )
        self.temporal_embedding_model_path = str(
            self.params.get("temporal_embedding_model_path") or DEFAULT_STEP3_BGE_M3_MODEL_PATH
        )
        self.device_preference = self.params.get("device_preference", "auto")
        self.grounding_threshold = float(self.params.get("grounding_threshold", 0.25))
        self.grounding_text_threshold = float(self.params.get("grounding_text_threshold", 0.25))
        self.clip_min_score = float(self.params.get("clip_min_score", 0.2))
        self.max_selected_captions = int(self.params.get("max_selected_captions", 4))
        self.max_key_items = int(self.params.get("max_key_items", 6))
        self.max_cot_generation_attempts = int(
            self.params.get("max_cot_generation_attempts", 3)
        )
        self.max_boxes_per_item = int(self.params.get("max_boxes_per_item", 3))
        self.embedding_max_length = int(self.params.get("embedding_max_length", 512))
        self.require_all_source_frames_in_cot = bool(
            self.params.get("require_all_source_frames_in_cot", True)
        )
        self._llm_client = None
        self._grounding_components = None
        self._clip_components = None
        self._bge_components = None
        self._llm_api_config = self._resolve_deepseek_api_config()

        if self.max_selected_captions <= 0:
            raise ValueError("max_selected_captions must be positive.")
        if self.max_key_items <= 0:
            raise ValueError("max_key_items must be positive.")
        if self.max_cot_generation_attempts <= 0:
            raise ValueError("max_cot_generation_attempts must be positive.")
        if self.max_boxes_per_item <= 0:
            raise ValueError("max_boxes_per_item must be positive.")
        if self.embedding_max_length <= 0:
            raise ValueError("embedding_max_length must be positive.")
        self._validate_model_paths()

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

    def _ray_map_kwargs(self) -> dict[str, Any]:
        runtime_device = resolve_torch_device(self.device_preference)
        if is_npu_device(runtime_device):
            num_npus = self.params.get("ray_num_npus")
            return {"resources": {"NPU": 1 if num_npus is None else float(num_npus)}}
        if is_cuda_device(runtime_device):
            num_gpus = self.params.get("ray_num_gpus")
            return {"num_gpus": 1 if num_gpus is None else float(num_gpus)}
        return {}

    def annotate(self, row: dict[str, Any]) -> dict[str, Any]:
        qa_items = row.get(self.qa_items_key) or []
        if not isinstance(qa_items, list) or not qa_items:
            raise ValueError("VideoEspresso Step 3 requires non-empty qa_items.")

        annotated_items = []
        spatial_count = 0
        temporal_count = 0
        for qa_item in qa_items:
            normalized_item = self._validate_qa_item(qa_item)
            text_evidence = self._extract_valid_text_evidence(normalized_item)
            spatial_annotations = self._build_spatial_annotations(
                text_evidence=text_evidence,
                evidence_frames=normalized_item["evidence_frames"],
            )
            temporal_annotations = self._retrieve_temporal_matches(
                selected_core_captions=text_evidence["selected_core_captions"],
                evidence_frames=normalized_item["evidence_frames"],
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
                "multimodal_cot_items": len(annotated_items),
                "spatial_annotations": spatial_count,
                "temporal_annotations": temporal_count,
            },
            "qa_items": annotated_items,
        }
        self._validate_compact_schema(compact)
        return compact

    def _resolve_deepseek_api_config(self) -> OpenAICompatibleConfig:
        explicit_config_values = any(
            self.params.get(key)
            for key in ("llm_base_url", "llm_api_key", "llm_model")
        )
        if explicit_config_values:
            config = OpenAICompatibleConfig(
                base_url=str(self.llm_base_url or ""),
                api_key=str(self.llm_api_key or ""),
                model=str(self.llm_model or ""),
                config_path=self.llm_config_path,
            )
        else:
            try:
                config = load_openai_compatible_config(
                    self.llm_config_path,
                    require_complete=True,
                )
            except ValueError as exc:
                raise ValueError(
                    "VideoEspresso Step 3 requires llm_base_url, llm_api_key, "
                    "and llm_model=deepseek-v4-flash, or a complete "
                    f"llm_config_path={self.llm_config_path}."
                ) from exc

        if not config.base_url or not config.api_key or config.model != "deepseek-v4-flash":
            raise ValueError(
                "VideoEspresso Step 3 requires llm_base_url, llm_api_key, "
                "and llm_model=deepseek-v4-flash."
            )
        self.llm_base_url = config.base_url
        self.llm_api_key = config.api_key
        self.llm_model = config.model
        return config

    def _resolve_llm_client(self):
        if self._llm_client is None:
            self._llm_client = create_openai_compatible_client(config=self._llm_api_config)
        return self._llm_client

    def _extract_valid_text_evidence(self, qa_item: dict[str, Any]) -> dict[str, Any]:
        retry_error = ""
        last_error: ValueError | None = None
        for _attempt in range(self.max_cot_generation_attempts):
            prompt_item = dict(qa_item)
            if retry_error:
                prompt_item["_retry_error"] = retry_error
            payload = self._call_deepseek_cot_extractor(prompt_item)
            try:
                return self._validate_deepseek_cot_payload(
                    payload=payload,
                    qa_item=qa_item,
                )
            except ValueError as exc:
                last_error = exc
                retry_error = str(exc)
        raise ValueError(
            "DeepSeek multimodal CoT annotator failed validation after "
            f"{self.max_cot_generation_attempts} attempt(s): {last_error}"
        )

    def _call_deepseek_cot_extractor(self, qa_item: dict[str, Any]) -> dict[str, Any]:
        prompt = self._format_cot_prompt(qa_item)
        response = self._resolve_llm_client().chat(
            messages=[{"role": "user", "content": prompt}],
            model=self.llm_model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            max_tokens=self.max_tokens,
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", "")
        if not content.strip():
            raise ValueError(
                "DeepSeek multimodal CoT annotator returned empty content; "
                f"finish_reason={finish_reason!r}."
            )
        payload = parse_llm_json_payload(content)
        if not isinstance(payload, dict):
            raise ValueError(
                "DeepSeek multimodal CoT annotator returned invalid JSON; "
                f"finish_reason={finish_reason!r}; content={content[:200]!r}"
            )
        return payload

    def _format_cot_prompt(self, qa_item: dict[str, Any]) -> str:
        frame_text = "\n".join(
            (
                f"- core_frame_id={frame['core_frame_id']}; "
                f"timestamp_sec={frame.get('timestamp_sec')}; "
                f"frame_index={frame.get('frame_index')}; "
                f"caption={frame.get('caption') or ''}"
            )
            for frame in qa_item["evidence_frames"]
        )
        reasoning_steps = "\n".join(f"- {step}" for step in qa_item.get("reasoning_steps") or [])
        return VIDEOESPRESSO_MULTIMODAL_COT_PROMPT.format(
            max_selected_captions=self.max_selected_captions,
            max_key_items=self.max_key_items,
            retry_feedback=self._format_retry_feedback(qa_item.get("_retry_error")),
            question=qa_item.get("question") or "",
            answer=qa_item.get("answer") or "",
            task=qa_item.get("task") or "",
            source_core_frame_ids=", ".join(qa_item.get("source_core_frame_ids") or []),
            reasoning_steps=reasoning_steps,
            evidence_summary=qa_item.get("evidence_summary") or "",
            frame_text=frame_text,
        )

    @staticmethod
    def _format_retry_feedback(retry_error: Any) -> str:
        retry_error_text = str(retry_error or "").strip()
        if not retry_error_text:
            return ""
        return (
            "Previous JSON failed validation: "
            f"{retry_error_text}\n"
            "Revise the JSON. Replace every non-localizable key_item with a "
            "box-localizable person/object/body part/object part/visible text/"
            "logo/sign/symbol from the listed frames."
        )

    def _validate_qa_item(self, qa_item: Any) -> dict[str, Any]:
        if not isinstance(qa_item, dict):
            raise ValueError("Each VideoEspresso Step 3 qa_item must be a dict.")
        required_fields = ("id", "question", "answer", "evidence_frames")
        missing_fields = [field for field in required_fields if not qa_item.get(field)]
        if missing_fields:
            raise ValueError(
                f"VideoEspresso Step 3 qa_item is missing fields: {missing_fields}"
            )
        evidence_frames = qa_item.get("evidence_frames")
        if not isinstance(evidence_frames, list) or not evidence_frames:
            raise ValueError(
                f"VideoEspresso Step 3 qa_item {qa_item.get('id')!r} "
                "requires non-empty evidence_frames."
            )
        normalized_frames = []
        seen_ids = set()
        for frame in evidence_frames:
            if not isinstance(frame, dict):
                raise ValueError("Each Step 3 evidence frame must be a dict.")
            frame_id = str(frame.get("core_frame_id") or "").strip()
            if not frame_id:
                raise ValueError("Step 3 evidence frame is missing core_frame_id.")
            if frame_id in seen_ids:
                raise ValueError(f"Duplicate Step 3 evidence frame id: {frame_id}")
            frame_path = str(frame.get("frame_path") or "").strip()
            if not frame_path or not Path(frame_path).is_file():
                raise FileNotFoundError(f"Step 3 evidence frame image not found: {frame_path}")
            caption = str(frame.get("caption") or "").strip()
            if not caption:
                raise ValueError(f"Step 3 evidence frame {frame_id} is missing caption.")
            seen_ids.add(frame_id)
            normalized_frames.append(
                {
                    "core_frame_id": frame_id,
                    "frame_path": frame_path,
                    "timestamp_sec": frame.get("timestamp_sec"),
                    "frame_index": frame.get("frame_index"),
                    "caption": caption,
                }
            )
        normalized = dict(qa_item)
        normalized["evidence_frames"] = normalized_frames
        evidence_frame_ids = [frame["core_frame_id"] for frame in normalized_frames]
        source_core_frame_ids = unique_preserve_order(
            str(frame_id).strip()
            for frame_id in (qa_item.get("source_core_frame_ids") or evidence_frame_ids)
            if str(frame_id).strip()
        )
        unknown_source_ids = [
            frame_id for frame_id in source_core_frame_ids if frame_id not in seen_ids
        ]
        if unknown_source_ids:
            raise ValueError(
                f"VideoEspresso Step 3 qa_item {qa_item.get('id')!r} "
                "source_core_frame_ids must be covered by evidence_frames: "
                f"{unknown_source_ids}"
            )
        normalized["source_core_frame_ids"] = source_core_frame_ids
        return normalized

    def _validate_deepseek_cot_payload(
        self,
        payload: dict[str, Any],
        qa_item: dict[str, Any],
    ) -> dict[str, Any]:
        frame_ids = {
            str(frame["core_frame_id"])
            for frame in qa_item.get("evidence_frames") or []
        }
        selected_raw = payload.get("selected_core_captions")
        if not isinstance(selected_raw, list) or not selected_raw:
            raise ValueError("DeepSeek multimodal CoT payload requires selected_core_captions.")
        if len(selected_raw) > self.max_selected_captions:
            raise ValueError(
                "DeepSeek multimodal CoT payload selected too many captions: "
                f"{len(selected_raw)} > {self.max_selected_captions}."
            )

        selected_core_captions = []
        unknown_ids = []
        for raw_item in selected_raw:
            if not isinstance(raw_item, dict):
                raise ValueError("selected_core_captions items must be dicts.")
            frame_id = str(raw_item.get("core_frame_id") or "").strip()
            if frame_id not in frame_ids:
                unknown_ids.append(frame_id)
                continue
            caption = str(raw_item.get("caption") or "").strip()
            if not caption:
                raise ValueError(f"selected_core_captions item {frame_id!r} is missing caption.")
            selected_core_captions.append(
                {
                    "core_frame_id": frame_id,
                    "caption": caption,
                    "reason": str(raw_item.get("reason") or "").strip(),
                }
            )
        if unknown_ids:
            raise ValueError(
                "DeepSeek multimodal CoT payload references unknown core_frame_ids: "
                f"{sorted(set(unknown_ids))}"
            )
        if self.require_all_source_frames_in_cot:
            selected_ids = {
                str(item.get("core_frame_id") or "")
                for item in selected_core_captions
            }
            missing_source_ids = [
                frame_id
                for frame_id in qa_item.get("source_core_frame_ids") or []
                if frame_id not in selected_ids
            ]
            if missing_source_ids:
                raise ValueError(
                    "DeepSeek multimodal CoT selected_core_captions must cover "
                    "source_core_frame_ids: "
                    f"{missing_source_ids}"
                )

        key_items_raw = payload.get("key_items")
        if not isinstance(key_items_raw, list) or not key_items_raw:
            raise ValueError("DeepSeek multimodal CoT payload requires key_items.")
        if len(key_items_raw) > self.max_key_items:
            raise ValueError(
                f"DeepSeek multimodal CoT payload selected too many key items: "
                f"{len(key_items_raw)} > {self.max_key_items}."
            )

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
            core_frame_ids = unique_preserve_order(
                str(frame_id).strip()
                for frame_id in raw_item.get("core_frame_ids") or []
                if str(frame_id).strip()
            )
            if not core_frame_ids:
                raise ValueError(f"key_items item {phrase!r} is missing core_frame_ids.")
            unknown_ids.extend(frame_id for frame_id in core_frame_ids if frame_id not in frame_ids)
            key_items.append(
                {
                    "phrase": phrase,
                    "core_frame_ids": core_frame_ids,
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
        if unknown_ids:
            raise ValueError(
                "DeepSeek multimodal CoT payload references unknown core_frame_ids: "
                f"{sorted(set(unknown_ids))}"
            )
        evidence = str(payload.get("evidence") or "").strip()
        if not evidence:
            raise ValueError("DeepSeek multimodal CoT payload requires evidence.")
        return {
            "selected_core_captions": selected_core_captions,
            "key_items": key_items,
            "evidence": evidence,
        }

    @staticmethod
    def _is_abstract_key_item_phrase(phrase: str) -> bool:
        normalized = " ".join(phrase.lower().replace("-", " ").split())
        tokens = set(normalized.split())
        return normalized in ABSTRACT_KEY_ITEM_PHRASES or bool(tokens & ABSTRACT_KEY_ITEM_PHRASES)

    def _build_spatial_annotations(
        self,
        text_evidence: dict[str, Any],
        evidence_frames: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        frames_by_id = {str(frame["core_frame_id"]): frame for frame in evidence_frames}
        annotations = []
        for key_item in text_evidence["key_items"]:
            phrase = key_item["phrase"]
            if self._is_abstract_key_item_phrase(phrase):
                continue
            for frame_id in key_item["core_frame_ids"]:
                frame = frames_by_id[frame_id]
                detections = self._detect_spatial_boxes(frame, phrase)[: self.max_boxes_per_item]
                for detection in detections:
                    bbox = [float(value) for value in detection.get("bbox_xyxy") or []]
                    if len(bbox) != 4:
                        continue
                    clip_score = float(self._clip_verify_box(frame, bbox, phrase))
                    if clip_score < self.clip_min_score:
                        continue
                    annotations.append(
                        {
                            "core_frame_id": frame_id,
                            "frame_path": frame["frame_path"],
                            "timestamp_sec": frame.get("timestamp_sec"),
                            "phrase": phrase,
                            "label": str(detection.get("label") or phrase),
                            "bbox_xyxy": bbox,
                            "grounding_score": float(detection.get("grounding_score") or 0.0),
                            "clip_score": clip_score,
                        }
                    )
        return annotations

    def _detect_spatial_boxes(self, frame: dict[str, Any], phrase: str) -> list[dict[str, Any]]:
        from PIL import Image

        processor, model, torch, device = self._load_grounding_components()
        image = Image.open(frame["frame_path"]).convert("RGB")
        inputs = processor(images=image, text=phrase, return_tensors="pt")
        input_ids = inputs.get("input_ids")
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        if input_ids is not None and hasattr(input_ids, "to"):
            input_ids = input_ids.to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        results = processor.post_process_grounded_object_detection(
            outputs,
            input_ids,
            threshold=self.grounding_threshold,
            text_threshold=self.grounding_text_threshold,
            target_sizes=[image.size[::-1]],
        )
        result = results[0] if results else {}
        boxes = result.get("boxes")
        scores = result.get("scores")
        labels = result.get("text_labels") or result.get("labels")
        boxes = [] if boxes is None else boxes
        scores = [] if scores is None else scores
        labels = [] if labels is None else labels
        detections = []
        for index, box in enumerate(boxes):
            score = scores[index] if index < len(scores) else 0.0
            label = labels[index] if index < len(labels) else phrase
            detections.append(
                {
                    "label": str(label),
                    "bbox_xyxy": [float(value) for value in box.detach().cpu().tolist()],
                    "grounding_score": float(score.detach().cpu().item() if hasattr(score, "detach") else score),
                }
            )
        return detections

    def _clip_verify_box(self, frame: dict[str, Any], bbox_xyxy: list[float], phrase: str) -> float:
        from PIL import Image

        processor, model, torch, device = self._load_clip_components()
        image = Image.open(frame["frame_path"]).convert("RGB")
        crop = image.crop(self._clamp_bbox_xyxy(bbox_xyxy, image.size))
        inputs = processor(text=[phrase], images=crop, return_tensors="pt", padding=True)
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            image_features = self._clip_feature_tensor(
                model.get_image_features(pixel_values=inputs["pixel_values"])
            )
            text_features = self._clip_feature_tensor(
                model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
            )
            image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)
            text_features = torch.nn.functional.normalize(text_features, p=2, dim=-1)
            score = (image_features @ text_features.T).squeeze()
        return float(score.detach().cpu().item())

    @staticmethod
    def _clip_feature_tensor(features: Any) -> Any:
        if hasattr(features, "pooler_output"):
            return features.pooler_output
        if isinstance(features, (tuple, list)) and features:
            return features[0]
        return features

    @staticmethod
    def _clamp_bbox_xyxy(bbox_xyxy: list[float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
        width, height = image_size
        x0 = max(0, min(width - 1, int(round(bbox_xyxy[0]))))
        y0 = max(0, min(height - 1, int(round(bbox_xyxy[1]))))
        x1 = max(x0 + 1, min(width, int(round(bbox_xyxy[2]))))
        y1 = max(y0 + 1, min(height, int(round(bbox_xyxy[3]))))
        return x0, y0, x1, y1

    def _retrieve_temporal_matches(
        self,
        selected_core_captions: list[dict[str, Any]],
        evidence_frames: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        queries = [
            str(item.get("caption") or "").strip()
            for item in selected_core_captions
            if str(item.get("caption") or "").strip()
        ]
        captions = [str(frame.get("caption") or "") for frame in evidence_frames]
        if not queries or not captions:
            return []

        query_embeddings = self._embed_texts(queries)
        caption_embeddings = self._embed_texts(captions)
        annotations = []
        for query, query_embedding in zip(queries, query_embeddings):
            if query_embedding is None:
                continue
            scores = [
                self._cosine_similarity(query_embedding, caption_embedding)
                if caption_embedding is not None
                else -1.0
                for caption_embedding in caption_embeddings
            ]
            best_index = int(np.argmax(np.asarray(scores, dtype=np.float32)))
            frame = evidence_frames[best_index]
            annotations.append(
                {
                    "query_caption": query,
                    "matched_core_frame_id": frame["core_frame_id"],
                    "timestamp_sec": frame.get("timestamp_sec"),
                    "frame_index": frame.get("frame_index"),
                    "caption": frame.get("caption"),
                    "bge_score": round(float(scores[best_index]), 6),
                }
            )
        return annotations

    def _embed_texts(self, texts: list[str]) -> list[list[float] | None]:
        tokenizer, model, torch, device = self._load_bge_components()
        valid_pairs = [
            (index, str(text).strip())
            for index, text in enumerate(texts)
            if str(text).strip()
        ]
        results: list[list[float] | None] = [None for _ in texts]
        if not valid_pairs:
            return results
        encoded = tokenizer(
            [text for _index, text in valid_pairs],
            padding=True,
            truncation=True,
            max_length=self.embedding_max_length,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        with torch.inference_mode():
            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(
                token_embeddings.size()
            )
            masked_embeddings = token_embeddings * attention_mask
            summed = masked_embeddings.sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1e-9)
            embeddings = summed / counts
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        for (index, _text), vector in zip(valid_pairs, embeddings.detach().cpu().tolist()):
            results[index] = [float(value) for value in vector]
        return results

    @staticmethod
    def _cosine_similarity(embedding_a: list[float], embedding_b: list[float]) -> float:
        vector_a = np.asarray(embedding_a, dtype=np.float32)
        vector_b = np.asarray(embedding_b, dtype=np.float32)
        norm_a = float(np.linalg.norm(vector_a))
        norm_b = float(np.linalg.norm(vector_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))

    def _load_grounding_components(self):
        if self._grounding_components is None:
            try:
                import torch
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for GroundingDINO spatial annotation."
                ) from exc
            device = resolve_torch_device(self.device_preference)
            processor = AutoProcessor.from_pretrained(
                self.grounding_dino_model_path,
                local_files_only=True,
            )
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.grounding_dino_model_path,
                local_files_only=True,
            )
            model.to(device)
            model.eval()
            self._grounding_components = (processor, model, torch, device)
        return self._grounding_components

    def _load_clip_components(self):
        if self._clip_components is None:
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for CLIP spatial verification."
                ) from exc
            device = resolve_torch_device(self.device_preference)
            processor = CLIPProcessor.from_pretrained(
                self.clip_model_path,
                local_files_only=True,
            )
            model = CLIPModel.from_pretrained(
                self.clip_model_path,
                local_files_only=True,
            )
            model.to(device)
            model.eval()
            self._clip_components = (processor, model, torch, device)
        return self._clip_components

    def _load_bge_components(self):
        if self._bge_components is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for BGE-M3 temporal annotation."
                ) from exc
            device = resolve_torch_device(self.device_preference)
            tokenizer = AutoTokenizer.from_pretrained(
                self.temporal_embedding_model_path,
                local_files_only=True,
            )
            model = AutoModel.from_pretrained(
                self.temporal_embedding_model_path,
                local_files_only=True,
            )
            model.to(device)
            model.eval()
            self._bge_components = (tokenizer, model, torch, device)
        return self._bge_components

    def _validate_model_paths(self) -> None:
        self._validate_hf_model_path(
            Path(self.grounding_dino_model_path),
            label="GroundingDINO",
            required_files=("config.json", "preprocessor_config.json", "tokenizer_config.json"),
        )
        self._validate_hf_model_path(
            Path(self.clip_model_path),
            label="CLIP-ViT-B/32",
            required_files=("config.json", "preprocessor_config.json", "tokenizer_config.json"),
        )
        self._validate_hf_model_path(
            Path(self.temporal_embedding_model_path),
            label="BGE-M3",
            required_files=("config.json", "tokenizer_config.json"),
        )

    @staticmethod
    def _validate_hf_model_path(
        path: Path,
        label: str,
        required_files: tuple[str, ...],
    ) -> None:
        has_weights = (path / "pytorch_model.bin").is_file() or any(
            path.glob("*.safetensors")
        )
        missing_files = [name for name in required_files if not (path / name).is_file()]
        if not path.is_dir() or not has_weights or missing_files:
            raise FileNotFoundError(f"{label} model files missing: {path}")

    @staticmethod
    def _validate_compact_schema(compact: dict[str, Any]) -> None:
        if set(compact) != {"schema_version", "video", "generation", "counts", "qa_items"}:
            raise ValueError(
                "VideoEspresso Step 3 compact schema must contain only "
                "schema_version, video, generation, counts, qa_items."
            )
        for item in compact.get("qa_items") or []:
            multimodal_cot = item.get("multimodal_cot")
            if not isinstance(multimodal_cot, dict):
                raise ValueError(
                    f"VideoEspresso Step 3 qa_item {item.get('id')!r} "
                    "is missing multimodal_cot."
                )
            missing_fields = [
                key
                for key in ("text_evidence", "spatial_annotations", "temporal_annotations")
                if key not in multimodal_cot
            ]
            if missing_fields:
                raise ValueError(
                    f"VideoEspresso Step 3 qa_item {item.get('id')!r} "
                    f"is missing multimodal_cot fields: {missing_fields}"
                )


__all__ = [
    "ABSTRACT_KEY_ITEM_PHRASES",
    "DEFAULT_CLIP_VIT_B32_MODEL_PATH",
    "DEFAULT_GROUNDING_DINO_MODEL_PATH",
    "DEFAULT_STEP3_BGE_M3_MODEL_PATH",
    "MULTIMODAL_COT_COMPACT_SCHEMA_VERSION",
    "VideoMultimodalCotAnnotationOperation",
]

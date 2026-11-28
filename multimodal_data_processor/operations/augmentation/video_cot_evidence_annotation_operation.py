from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .video_augmentation_operator import VideoAugmentationOperation
from .video_core_frame_selection_operation import DEFAULT_DEEPSEEK_CONFIG_PATH
from .video_qae_materialization_operation import (
    VideoQaeMaterializationOperation,
    parse_llm_json_payload,
)
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.device import is_cuda_device, is_npu_device, resolve_torch_device
from ...utils.llm_api_config import (
    OpenAICompatibleConfig,
    create_openai_compatible_client,
    load_openai_compatible_config,
)
from ...utils.video_ops_utils import unique_preserve_order


DEFAULT_QWEN3_VL_MODEL_PATH = "/data/llm_models/Qwen3-VL-4B-Instruct"

VIDEOESPRESSO_TASK_TAXONOMY = [
    "Narrative Analysis",
    "Event Dynamic",
    "Preparation Steps",
    "Causal Analysis",
    "Theme Analysis",
    "Contextual Analysis",
    "Influence Analysis",
    "Role Analysis",
    "Interaction Analysis",
    "Behavior Analysis",
    "Emotion Analysis",
    "Cooking Process",
    "Traffic Analysis",
    "Situation Analysis",
]

VIDEOESPRESSO_TASK_ALIASES = {
    "Event Dynamic Analysis": "Event Dynamic",
    "Preparation Steps / Ingredient Analysis": "Preparation Steps",
}


def canonicalize_videoespresso_task(task: Any) -> str:
    normalized = str(task or "").strip()
    return VIDEOESPRESSO_TASK_ALIASES.get(normalized, normalized)


VIDEOESPRESSO_TASK_SCHEDULE = [
    "Event Dynamic",
    "Interaction Analysis",
    "Emotion Analysis",
    "Behavior Analysis",
    "Contextual Analysis",
    "Causal Analysis",
    "Role Analysis",
    "Situation Analysis",
    "Narrative Analysis",
    "Influence Analysis",
    "Theme Analysis",
    "Preparation Steps",
    "Cooking Process",
    "Traffic Analysis",
]

VIDEOESPRESSO_HIGH_LEVEL_TASKS = (
    "Causal Analysis",
    "Theme Analysis",
    "Influence Analysis",
    "Role Analysis",
)

VIDEOESPRESSO_REASONING_AXES = (
    "temporal_change",
    "causal_cue",
    "contrast",
    "interaction",
    "role_state",
    "situation_inference",
)

VIDEOESPRESSO_TASK_REASONING_AXES = {
    "Narrative Analysis": {"temporal_change", "causal_cue", "contrast", "situation_inference"},
    "Event Dynamic": {"temporal_change", "contrast", "causal_cue"},
    "Preparation Steps": {"temporal_change", "causal_cue"},
    "Causal Analysis": {"causal_cue", "temporal_change"},
    "Theme Analysis": {"situation_inference", "contrast", "role_state"},
    "Contextual Analysis": {"situation_inference", "contrast", "role_state"},
    "Influence Analysis": {"causal_cue", "interaction", "role_state"},
    "Role Analysis": {"role_state", "interaction", "contrast"},
    "Interaction Analysis": {"interaction", "causal_cue", "contrast"},
    "Behavior Analysis": {"temporal_change", "role_state", "interaction", "contrast"},
    "Emotion Analysis": {"temporal_change", "contrast", "role_state"},
    "Cooking Process": {"temporal_change", "causal_cue"},
    "Traffic Analysis": {"temporal_change", "causal_cue", "situation_inference"},
    "Situation Analysis": {"situation_inference", "temporal_change", "contrast"},
}

TASK_SUPPORT_LEVEL_RANK = {
    "strong": 3,
    "high": 3,
    "medium": 2,
    "weak": 1,
    "low": 1,
}

SHALLOW_QUESTION_PREFIXES = (
    "what emotion",
    "what expression",
    "what color",
    "where is",
    "where are",
    "what is visible",
    "what is the person holding",
    "what is the object",
)

VIDEOESPRESSO_QA_PROMPT = """
You are generating open-ended video reasoning QA data.

Use only the provided core frame captions and timestamps. Do not add outside
knowledge. Each answer must be directly supported by the selected core frames.
Return the JSON object immediately. Do not include markdown, prose, or long
deliberation outside the requested fields. Keep the whole response compact.
Generate reasoning-heavy questions that require temporal, causal, contrastive, state-change, or interaction reasoning across visible evidence.
Do not ask single-frame object lookup or caption-copy questions when a multi-frame reasoning question is possible.
Do not restate or lightly paraphrase any single candidate caption. Each answer must synthesize at least two cited frames.
The answer must give a complete narrative, causal, or intent inference supported by those frames.
The answer must explain the narrative progression, causal cue, intent, or role/state shift supported by those frames.
Use the assigned task slots exactly: qa_items[0].task must match slot 1,
qa_items[1].task must match slot 2, and so on. Do not collapse every item into
Event Dynamic.
If a slot declares required_reasoning_axis, qa_items[i].reasoning_axis must
match that axis exactly.

Banned shallow question patterns:
- What is the person/object holding?
- What emotion/expression does the person show?
- What color is the object/eyes/clothing?
- Where is the person/object?
- What is visible in the frame?
- What emotional state does the person show?

Prefer reasoning question stems such as:
- How does the visible state change across these frames?
- What visual evidence suggests the interaction or mood has changed?
- Why can we infer a before/after shift from the selected frames?
- How do the earlier and later frames contrast?
- What change in posture, grouping, gaze direction, or object use suggests an intent?

Task-specific generation rules:
- Causal Analysis must ask why a visible cue supports an immediate cause/effect or intent inference.
- Theme Analysis must infer a broader scene theme, social situation, or purpose from repeated context, visible text, signs, logos, or symbolic objects.
- Influence Analysis must explain how one visible actor, object, or environmental cue affects another state or action.
- Narrative Analysis must connect a visible before/after progression into a compact storyline.
- Traffic Analysis and Cooking Process must stay domain-specific and cite concrete road/cooking evidence.

VideoEspresso task taxonomy candidates:
{task_taxonomy}
The taxonomy includes domain-specific categories such as Cooking Process and
Traffic Analysis; use them only when assigned and visually supported.

Assigned task slots for this request:
{assigned_task_slots}

Allowed reasoning axes for assigned task slots:
{assigned_task_axis_rules}
For each item, choose reasoning_axis only from that slot's allowed_reasoning_axes.

Reasoning axis candidates:
{reasoning_axes}
Choose one reasoning_axis for each QA item. It must match the assigned task:
- temporal_change: visible before/after state or event change across frames.
- causal_cue: visible cue that supports an immediate cause/effect inference.
- contrast: visual difference between frames, subjects, or states.
- interaction: relation or response between actors or actor/object.
- role_state: visible role, intent, or state inferred from actions/posture.
- situation_inference: scene-level condition inferred from visible context.

Return exactly {qa_count} QA item(s) as one JSON object:
{{
  "qa_items": [
    {{
      "task": "Event Dynamic",
      "reasoning_axis": "temporal_change",
      "question": "What visible change occurs after the man looks surprised?",
      "answer": "The later frame shows a calmer reaction, so the scene shifts from surprise toward relief rather than simply continuing the same expression.",
      "evidence_summary": "The frames show the character changing from surprise to a calm smile.",
      "reasoning_steps": [
        "Identify the earlier surprised expression.",
        "Compare it with the later smiling expression."
      ],
      "core_frame_ids": ["core_000001", "core_000002"]
    }}
  ]
}}

Rules:
1. question must be under 22 English words.
2. answer must be under 65 English words.
3. reasoning_steps must contain 2 or 3 short evidence-grounded steps.
4. core_frame_ids must be selected only from the listed candidate frames.
5. Use at most {max_core_frames_per_qa} core frame ids per QA item.
6. When 2 or more candidate frames are available, cite at least 2 core_frame_ids and ask about a visible change, contrast, causal cue, interaction, or before/after state.
7. For groups with 2 or more candidate frames, every question should be answerable only by comparing the cited frames, not by reading one caption.
8. evidence_summary must summarize the cross-frame evidence used for the answer, not mention unrelated objects.
9. reasoning_axis must be copied exactly from the reasoning axis candidates and must fit the assigned task.
10. answer must name the inferred relation/change first, then cite the visible cue; do not copy a caption sentence as the answer.

Candidate core frames:
{core_frame_text}
"""


class VideoCotEvidenceAnnotationOperation(VideoAugmentationOperation):
    """Generate VideoEspresso Step 2 QA drafts and bind CoT evidence frames."""

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "基于 VideoEspresso core frames 生成 compact QA/evidence annotation",
        "params": {
            "core_frames_key": {"type": "string", "required": False, "default": "core_frames"},
            "description_units_key": {
                "type": "string",
                "required": False,
                "default": "description_units",
            },
            "samples_key": {"type": "string", "required": False, "default": "samples"},
            "compact_schema_version": {
                "type": "string",
                "required": False,
                "default": "videoespresso_reasoning_qa_compact_v1",
            },
            "generator_prompt_version": {"type": "string", "required": False, "default": ""},
            "source_core_frame_result": {"type": "string", "required": False, "default": ""},
            "qa_per_caption_group": {"type": "integer", "required": False, "default": 2},
            "max_core_frames_per_qa": {"type": "integer", "required": False, "default": 3},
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
            "qa_json_retry_count": {"type": "integer", "required": False, "default": 1},
            "required_task_slots": {"type": "array", "required": False, "default": None},
            "required_reasoning_axis_slots": {
                "type": "array",
                "required": False,
                "default": None,
            },
            "materialization_params": {"type": "object", "required": False, "default": None},
            "ray_num_gpus": {"type": "number", "required": False, "default": None},
            "ray_num_npus": {"type": "number", "required": False, "default": None},
        },
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        super().__init__(params)
        self.core_frames_key = self.params.get("core_frames_key", "core_frames")
        self.description_units_key = self.params.get(
            "description_units_key",
            "description_units",
        )
        self.samples_key = self.params.get("samples_key", "samples")
        self.compact_schema_version = self.params.get(
            "compact_schema_version",
            "videoespresso_reasoning_qa_compact_v1",
        )
        self.generator_prompt_version = self.params.get("generator_prompt_version", "")
        self.source_core_frame_result = self.params.get("source_core_frame_result", "")
        self.qa_per_caption_group = int(self.params.get("qa_per_caption_group", 2))
        self.max_core_frames_per_qa = int(self.params.get("max_core_frames_per_qa", 3))
        self.llm_config_path = str(
            self.params.get("llm_config_path") or DEFAULT_DEEPSEEK_CONFIG_PATH
        )
        self.llm_base_url = self.params.get("llm_base_url")
        self.llm_api_key = self.params.get("llm_api_key")
        self.llm_model = self.params.get("llm_model")
        self.temperature = float(self.params.get("temperature", 0.0))
        self.max_tokens = int(self.params.get("max_tokens", 1600))
        self.qa_json_retry_count = max(0, int(self.params.get("qa_json_retry_count", 1)))
        self.required_task_slots = self._normalize_required_task_slots(
            self.params.get("required_task_slots")
        )
        self.required_reasoning_axis_slots = self._normalize_required_reasoning_axis_slots(
            self.params.get("required_reasoning_axis_slots")
        )
        self.materialization_params = self._materialization_params()
        self._llm_client = None
        self._materializer = None
        self._llm_api_config = self._resolve_deepseek_api_config()

        if self.qa_per_caption_group <= 0:
            raise ValueError("qa_per_caption_group must be positive.")
        if self.max_core_frames_per_qa <= 0:
            raise ValueError("max_core_frames_per_qa must be positive.")
        if (
            self.required_reasoning_axis_slots
            and self.required_task_slots
            and len(self.required_reasoning_axis_slots) != len(self.required_task_slots)
        ):
            raise ValueError(
                "required_reasoning_axis_slots must have the same length as "
                "required_task_slots."
            )
        if self.materialization_params.get("use_llm_client", True) and self.materialization_params.get(
            "use_local_vlm_client",
            False,
        ):
            self._validate_qwen3_vl_model_path(self.materialization_params.get("vlm_model_path"))

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        def annotate_row(row):
            row = dict(row)
            return self.annotate(
                core_frames=row.get(self.core_frames_key) or [],
                description_units=row.get(self.description_units_key) or [],
                samples=row.get(self.samples_key) or [],
                video_id=row.get("video_id") or row.get("id") or row.get("source_id"),
                video_path=row.get("video_path") or row.get("video_uri") or row.get("source_uri"),
                source_core_frame_result=(
                    row.get("core_frame_result_path")
                    or row.get("source_core_frame_result")
                    or self.source_core_frame_result
                ),
                task_support=row.get("task_support"),
            )

        ray_map_kwargs = self._ray_map_kwargs()
        if ray_map_kwargs:
            return MultimodalDataset(
                dataset.dataset.map(annotate_row, **ray_map_kwargs),
                dataset.modalities,
                dataset.validation_config,
                **dataset.kwargs,
            )
        return dataset.map(annotate_row)

    def annotate(
        self,
        core_frames: list[dict[str, Any]],
        description_units: list[dict[str, Any]],
        samples: list[dict[str, Any]],
        video_id: Any = None,
        video_path: Any = None,
        source_core_frame_result: Any = None,
        task_support: Any = None,
    ) -> dict[str, Any]:
        core_frames = self._validate_core_frames(core_frames)
        core_frames_by_id = {str(item["core_frame_id"]): item for item in core_frames}
        qa_drafts = self._generate_qa_drafts(core_frames, task_support=task_support)

        scaffold_units, evidence_units = self._build_scaffold_and_evidence_units(
            qa_drafts=qa_drafts,
            core_frames_by_id=core_frames_by_id,
            description_units=description_units,
        )
        materialization_result = self._materializer_op().materialize(
            scaffold_units=scaffold_units,
            qa_drafts=qa_drafts,
            evidence_units=evidence_units,
            temporal_structures=[],
            description_units=description_units,
            text_signals=[],
            samples=samples,
        )
        qae_triplets = [dict(item) for item in materialization_result["qae_triplets"]]
        self._enrich_triplets_with_cot_evidence(
            qae_triplets=qae_triplets,
            qa_drafts=qa_drafts,
            core_frames_by_id=core_frames_by_id,
        )
        if not qae_triplets:
            raise ValueError("VideoEspresso Step 2 produced no qae_triplets.")
        return self._build_compact_schema(
            video_id=video_id,
            video_path=video_path,
            source_core_frame_result=source_core_frame_result or self.source_core_frame_result,
            core_frames=core_frames,
            qa_drafts=qa_drafts,
            qae_triplets=qae_triplets,
        )

    def _build_compact_schema(
        self,
        video_id: Any,
        video_path: Any,
        source_core_frame_result: Any,
        core_frames: list[dict[str, Any]],
        qa_drafts: list[dict[str, Any]],
        qae_triplets: list[dict[str, Any]],
    ) -> dict[str, Any]:
        core_frames_by_id = {str(item["core_frame_id"]): item for item in core_frames}
        qa_by_id = {str(item["qa_draft_id"]): item for item in qa_drafts}
        qa_items = []
        for triplet in qae_triplets:
            draft_id = str(triplet.get("source_qa_draft_id") or "")
            draft = qa_by_id.get(draft_id)
            if draft is None:
                raise ValueError(
                    "VideoEspresso compact export requires each qae_triplet to include "
                    f"a known source_qa_draft_id; got {draft_id!r}."
                )
            cot_evidence = triplet.get("cot_evidence") or {}
            source_core_frame_ids = unique_preserve_order(
                str(frame_id).strip()
                for frame_id in (
                    cot_evidence.get("source_core_frame_ids")
                    or draft.get("source_core_frame_ids")
                    or []
                )
                if str(frame_id).strip()
            )
            qa_items.append(
                {
                    "id": draft["qa_draft_id"],
                    "triplet_id": str(triplet.get("triplet_id") or triplet.get("id") or ""),
                    "task": str(draft.get("task") or triplet.get("question_type") or "Video Reasoning"),
                    "reasoning_axis": str(draft.get("reasoning_axis") or ""),
                    "question": str(draft.get("question") or triplet.get("question") or ""),
                    "answer": str(draft.get("answer") or triplet.get("answer") or ""),
                    "reasoning_steps": [
                        str(step)
                        for step in (
                            triplet.get("reasoning_steps")
                            or cot_evidence.get("reasoning_steps")
                            or draft.get("reasoning_steps")
                            or []
                        )
                    ],
                    "evidence_summary": str(
                        cot_evidence.get("evidence_summary")
                        or draft.get("evidence_summary")
                        or ""
                    ),
                    "evidence_frame_rationale": str(
                        draft.get("evidence_summary")
                        or cot_evidence.get("evidence_summary")
                        or triplet.get("evidence_frame_rationale")
                        or ""
                    ),
                    "source_core_frame_ids": source_core_frame_ids,
                    "evidence_frames": self._compact_evidence_frames(
                        triplet=triplet,
                        source_core_frame_ids=source_core_frame_ids,
                        core_frames_by_id=core_frames_by_id,
                    ),
                }
            )
        if not qa_items:
            raise ValueError("VideoEspresso Step 2 produced no compact qa_items.")

        compact = {
            "schema_version": self.compact_schema_version,
            "video": {
                "id": str(video_id or ""),
                "path": str(video_path or ""),
            },
            "generation": {
                "qa_model": self.llm_model,
                "evidence_model": self._evidence_model_name(),
                "generator_prompt_version": str(self.generator_prompt_version or ""),
                "source_core_frame_result": str(source_core_frame_result or ""),
            },
            "counts": {
                "core_frames": len(core_frames),
                "caption_groups": len(self._core_frame_groups(core_frames)),
                "qa_items": len(qa_items),
            },
            "qa_items": qa_items,
        }
        self._validate_compact_schema(compact)
        return compact

    def _compact_evidence_frames(
        self,
        triplet: dict[str, Any],
        source_core_frame_ids: list[str],
        core_frames_by_id: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        core_frames_by_path = {
            str(frame.get("frame_path") or ""): frame
            for frame in core_frames_by_id.values()
        }
        image_refs = (triplet.get("evidence_refs") or {}).get("image") or {}
        selected_core_frame_ids = []
        for frame_path in image_refs.get("frame_paths") or []:
            frame = core_frames_by_path.get(str(frame_path))
            if frame is not None:
                selected_core_frame_ids.append(str(frame["core_frame_id"]))
        selected_core_frame_ids = unique_preserve_order(
            list(source_core_frame_ids) + selected_core_frame_ids
        )

        frames = []
        for frame_id in unique_preserve_order(selected_core_frame_ids):
            frame = core_frames_by_id.get(str(frame_id))
            if frame is None:
                continue
            frames.append(
                {
                    "core_frame_id": str(frame["core_frame_id"]),
                    "frame_path": str(frame.get("frame_path") or ""),
                    "timestamp_sec": frame.get("timestamp_sec"),
                    "frame_index": frame.get("frame_index"),
                    "caption": str(frame.get("caption") or ""),
                }
            )
        return frames

    def _evidence_model_name(self) -> str:
        model_path = self.materialization_params.get("vlm_model_path")
        if model_path:
            return Path(str(model_path)).name
        return "Qwen3-VL-4B-Instruct"

    @staticmethod
    def _validate_compact_schema(compact: dict[str, Any]) -> None:
        forbidden_top_level_keys = {
            "core_frames",
            "core_frame_result",
            "samples",
            "description_units",
            "qa_drafts",
            "scaffold_units",
            "evidence_units",
            "qa_units",
            "qae_triplets",
            "reasoning_units",
            "cot_evidence_annotation_result",
            "materialization_result",
            "provenance",
        }
        leaked_keys = forbidden_top_level_keys.intersection(compact)
        if leaked_keys:
            raise ValueError(
                "VideoEspresso compact schema leaked intermediate keys: "
                f"{sorted(leaked_keys)}"
            )
        for item in compact.get("qa_items") or []:
            missing_fields = [
                key
                for key in (
                    "id",
                    "task",
                    "reasoning_axis",
                    "question",
                    "answer",
                    "reasoning_steps",
                    "evidence_frames",
                )
                if not item.get(key)
            ]
            if missing_fields:
                raise ValueError(
                    f"VideoEspresso compact QA item {item.get('id')!r} "
                    f"is missing fields: {missing_fields}"
                )
            source_ids = {
                str(frame_id)
                for frame_id in item.get("source_core_frame_ids") or []
                if str(frame_id)
            }
            evidence_ids = {
                str(frame.get("core_frame_id"))
                for frame in item.get("evidence_frames") or []
                if str(frame.get("core_frame_id"))
            }
            missing_evidence_ids = source_ids - evidence_ids
            if missing_evidence_ids:
                raise ValueError(
                    f"VideoEspresso compact QA item {item.get('id')!r} "
                    "evidence_frames must cover source_core_frame_ids: "
                    f"{sorted(missing_evidence_ids)}"
                )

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
                    "VideoEspresso Step 2 requires llm_base_url, llm_api_key, "
                    "and llm_model=deepseek-v4-flash, or a complete "
                    f"llm_config_path={self.llm_config_path}."
                ) from exc

        if not config.base_url or not config.api_key or config.model != "deepseek-v4-flash":
            raise ValueError(
                "VideoEspresso Step 2 requires llm_base_url, llm_api_key, "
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

    def _materializer_op(self) -> VideoQaeMaterializationOperation:
        if self._materializer is None:
            self._materializer = VideoQaeMaterializationOperation(self.materialization_params)
        return self._materializer

    def _materialization_params(self) -> dict[str, Any]:
        raw = self.params.get("materialization_params") or {}
        if not isinstance(raw, dict):
            raise ValueError("materialization_params must be a dict.")
        params = dict(raw)
        params.setdefault("use_llm_client", True)
        if params.get("use_llm_client", True):
            params.setdefault("require_llm_client", True)
            params.setdefault("use_local_vlm_client", True)
            params.setdefault("vlm_model_path", DEFAULT_QWEN3_VL_MODEL_PATH)
            params.setdefault("vlm_local_files_only", True)
            params.setdefault("vlm_device_preference", "auto")
            params.setdefault("vlm_max_new_tokens", 384)
            params.setdefault("llm_json_retry_count", 0)
        params.setdefault("max_evidence_images", self.max_core_frames_per_qa)
        params.setdefault("materialization_mode", "DRAFT_BINDING")
        params.setdefault("triplet_type", "multihop")
        return params

    def _ray_map_kwargs(self) -> dict[str, Any]:
        if not (
            self.materialization_params.get("use_llm_client", True)
            and self.materialization_params.get("use_local_vlm_client", False)
        ):
            return {}
        runtime_device = resolve_torch_device(
            self.materialization_params.get("vlm_device_preference", "auto")
        )
        if is_npu_device(runtime_device):
            num_npus = self.params.get("ray_num_npus")
            num_npus = self.materialization_params.get("ray_num_npus", num_npus)
            return {"resources": {"NPU": 1 if num_npus is None else float(num_npus)}}
        if is_cuda_device(runtime_device):
            num_gpus = self.params.get("ray_num_gpus")
            num_gpus = self.materialization_params.get("ray_num_gpus", num_gpus)
            return {"num_gpus": 1 if num_gpus is None else float(num_gpus)}
        return {}

    @staticmethod
    def _validate_qwen3_vl_model_path(model_path: Any) -> None:
        path = Path(str(model_path or ""))
        if (
            not path.is_dir()
            or not (path / "config.json").is_file()
            or not any(path.glob("*.safetensors"))
        ):
            raise FileNotFoundError(f"Qwen3-VL materializer model files missing: {path}")

    @staticmethod
    def _validate_core_frames(core_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not core_frames:
            raise ValueError("Missing core_frames for VideoEspresso Step 2.")
        normalized = []
        seen_ids = set()
        for item in core_frames:
            if not isinstance(item, dict):
                raise ValueError("Each core frame must be a dict.")
            frame_id = str(item.get("core_frame_id") or "").strip()
            if not frame_id:
                raise ValueError("Core frame is missing core_frame_id.")
            if frame_id in seen_ids:
                raise ValueError(f"Duplicate core_frame_id: {frame_id}")
            frame_path = str(item.get("frame_path") or "").strip()
            if not frame_path or not Path(frame_path).is_file():
                raise FileNotFoundError(f"Core frame image not found: {frame_path}")
            caption = str(item.get("caption") or "").strip()
            if not caption:
                raise ValueError(f"Core frame {frame_id} is missing caption.")
            seen_ids.add(frame_id)
            normalized.append(dict(item))
        return normalized

    def _generate_qa_drafts(
        self,
        core_frames: list[dict[str, Any]],
        task_support: Any = None,
    ) -> list[dict[str, Any]]:
        qa_drafts = []
        for group_index, (group_id, group) in enumerate(self._qa_candidate_groups(core_frames)):
            assigned_tasks = self._assigned_tasks_for_group(group_index, group, task_support)
            assigned_axes = self._assigned_reasoning_axes_for_group(group_index)
            qa_items = None
            last_error = ""
            for retry_index in range(self.qa_json_retry_count + 1):
                try:
                    payload = self._call_deepseek_qa_generator(
                        group_id,
                        group,
                        assigned_tasks,
                        assigned_axes,
                        retry_error=last_error if retry_index else None,
                    )
                    qa_items = self._validate_qa_payload(
                        payload,
                        group_id,
                        group,
                        assigned_tasks,
                        assigned_axes,
                    )
                    break
                except ValueError as exc:
                    last_error = str(exc)
                    if retry_index >= self.qa_json_retry_count:
                        raise ValueError(
                            "DeepSeek QA generator failed validation for "
                            f"{group_id} after {retry_index + 1} attempt(s): {last_error}"
                        ) from exc
            if qa_items is None:
                raise ValueError(f"DeepSeek QA generator produced no valid qa_items for {group_id}.")
            for item in qa_items:
                draft_index = len(qa_drafts) + 1
                qa_drafts.append(
                    {
                        "qa_draft_id": f"qa_{draft_index:06d}",
                        "question": item["question"],
                        "answer": item["answer"],
                        "task": item["task"],
                        "reasoning_axis": item["reasoning_axis"],
                        "evidence_summary": item["evidence_summary"],
                        "reasoning_steps": item["reasoning_steps"],
                        "source_core_frame_ids": item["core_frame_ids"],
                        "source_caption_group_id": group_id,
                        "generated_by": self.llm_model,
                    }
                )
        if not qa_drafts:
            raise ValueError("DeepSeek QA generator produced no qa_drafts.")
        return qa_drafts

    def _call_deepseek_qa_generator(
        self,
        group_id: str,
        group: list[dict[str, Any]],
        assigned_tasks: list[str],
        assigned_axes: list[str | None] | None = None,
        retry_error: str | None = None,
    ) -> dict[str, Any]:
        assigned_axes = assigned_axes or [None for _ in assigned_tasks]
        core_frame_text = "\n".join(
            self._format_core_frame_candidate(index, item)
            for index, item in enumerate(group, start=1)
        )
        prompt = VIDEOESPRESSO_QA_PROMPT.format(
            task_taxonomy="\n".join(f"- {task}" for task in VIDEOESPRESSO_TASK_TAXONOMY),
            assigned_task_slots="\n".join(
                f"{index}. task={task}"
                for index, task in enumerate(assigned_tasks, start=1)
            ),
            assigned_task_axis_rules="\n".join(
                self._format_assigned_axis_rule(index, task, assigned_axes[index - 1])
                for index, task in enumerate(assigned_tasks, start=1)
            ),
            reasoning_axes="\n".join(f"- {axis}" for axis in VIDEOESPRESSO_REASONING_AXES),
            qa_count=self.qa_per_caption_group,
            max_core_frames_per_qa=self.max_core_frames_per_qa,
            core_frame_text=f"caption_group_id={group_id}\n{core_frame_text}",
        )
        if retry_error:
            prompt = (
                f"{prompt}\n\n"
                "Previous output failed validation:\n"
                f"{retry_error}\n\n"
                "Regenerate the full JSON object from scratch. Keep exactly the same "
                "qa_items schema, include 2 or 3 non-empty reasoning_steps for every "
                "item, and use only the assigned task slots and listed core_frame_ids."
            )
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
                "DeepSeek QA generator returned empty content for "
                f"{group_id}; finish_reason={finish_reason!r}."
            )
        payload = parse_llm_json_payload(content)
        if not isinstance(payload, dict):
            raise ValueError(
                "DeepSeek QA generator returned invalid JSON for "
                f"{group_id}; finish_reason={finish_reason!r}; content={content[:200]!r}"
            )
        return payload

    @staticmethod
    def _format_core_frame_candidate(index: int, item: dict[str, Any]) -> str:
        return (
            f"{index}. core_frame_id={item['core_frame_id']}; "
            f"sample_id={item.get('source_sample_id') or ''}; "
            f"segment_id={item.get('segment_id') or ''}; "
            f"timestamp_sec={item.get('timestamp_sec')}; "
            f"reasoning_role={item.get('reasoning_role') or ''}; "
            f"caption={item.get('caption') or ''}"
        )

    def _validate_qa_payload(
        self,
        payload: dict[str, Any],
        group_id: str,
        group: list[dict[str, Any]],
        assigned_tasks: Optional[list[str]] = None,
        assigned_axes: Optional[list[str | None]] = None,
    ) -> list[dict[str, Any]]:
        qa_items = payload.get("qa_items")
        if not isinstance(qa_items, list) or not qa_items:
            raise ValueError(f"DeepSeek QA generator returned no qa_items for {group_id}.")
        if len(qa_items) != self.qa_per_caption_group:
            raise ValueError(
                f"DeepSeek QA generator must return exactly {self.qa_per_caption_group} "
                f"qa_items for {group_id}; got {len(qa_items)}."
            )
        group_frame_ids = {str(item["core_frame_id"]) for item in group}
        validated = []
        for index, raw_item in enumerate(qa_items, start=1):
            if not isinstance(raw_item, dict):
                raise ValueError(f"QA item {index} for {group_id} must be a dict.")
            question = str(raw_item.get("question") or "").strip()
            answer = str(raw_item.get("answer") or "").strip()
            task = canonicalize_videoespresso_task(raw_item.get("task"))
            reasoning_axis = str(raw_item.get("reasoning_axis") or "").strip()
            evidence_summary = str(raw_item.get("evidence_summary") or "").strip()
            reasoning_steps = [
                str(step).strip()
                for step in raw_item.get("reasoning_steps") or []
                if str(step).strip()
            ]
            core_frame_ids = unique_preserve_order(
                str(frame_id).strip()
                for frame_id in raw_item.get("core_frame_ids") or []
                if str(frame_id).strip()
            )
            missing_fields = [
                name
                for name, value in (
                    ("task", task),
                    ("reasoning_axis", reasoning_axis),
                    ("question", question),
                    ("answer", answer),
                    ("evidence_summary", evidence_summary),
                    ("reasoning_steps", reasoning_steps),
                    ("core_frame_ids", core_frame_ids),
                )
                if not value
            ]
            if missing_fields:
                raise ValueError(
                    f"QA item {index} for {group_id} is missing fields: {missing_fields}"
                )
            if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                raise ValueError(
                    f"QA item {index} for {group_id} uses unknown VideoEspresso task: {task}"
                )
            if reasoning_axis not in VIDEOESPRESSO_REASONING_AXES:
                raise ValueError(
                    f"QA item {index} for {group_id} uses unknown reasoning_axis: "
                    f"{reasoning_axis!r}."
                )
            if not self._task_axis_compatible(task, reasoning_axis):
                raise ValueError(
                    f"QA item {index} for {group_id} uses reasoning_axis "
                    f"{reasoning_axis!r} that is incompatible with task {task!r}."
                )
            if assigned_tasks and task != canonicalize_videoespresso_task(assigned_tasks[index - 1]):
                raise ValueError(
                    f"QA item {index} for {group_id} must use assigned task "
                    f"{assigned_tasks[index - 1]!r}; got {task!r}."
                )
            if assigned_axes and assigned_axes[index - 1]:
                required_axis = str(assigned_axes[index - 1])
                if reasoning_axis != required_axis:
                    raise ValueError(
                        f"QA item {index} for {group_id} must use required reasoning_axis "
                        f"{required_axis!r}; got {reasoning_axis!r}."
                    )
            unknown_ids = [frame_id for frame_id in core_frame_ids if frame_id not in group_frame_ids]
            if unknown_ids:
                raise ValueError(
                    f"QA item {index} for {group_id} references unknown core_frame_ids: "
                    f"{unknown_ids}"
                )
            if len(core_frame_ids) > self.max_core_frames_per_qa:
                raise ValueError(
                    f"QA item {index} for {group_id} references more than "
                    f"{self.max_core_frames_per_qa} core frames."
                )
            if len(group_frame_ids) >= 2 and len(core_frame_ids) < 2:
                raise ValueError(
                    f"QA item {index} for {group_id} must cite at least 2 core_frame_ids "
                    "when 2 or more candidate frames are available."
                )
            if len(reasoning_steps) not in (2, 3):
                raise ValueError(
                    f"QA item {index} for {group_id} must include 2 or 3 reasoning_steps."
                )
            validated.append(
                {
                    "task": task,
                    "reasoning_axis": reasoning_axis,
                    "question": question,
                    "answer": answer,
                    "evidence_summary": evidence_summary,
                    "reasoning_steps": reasoning_steps,
                    "core_frame_ids": core_frame_ids,
                }
            )
        return validated

    def _qa_candidate_groups(
        self,
        core_frames: list[dict[str, Any]],
    ) -> list[tuple[str, list[dict[str, Any]]]]:
        groups = self._core_frame_groups(core_frames)
        candidate_groups = []
        for index, (group_id, group) in enumerate(groups):
            candidates = list(group)
            if len(candidates) < 2 and self.max_core_frames_per_qa >= 2:
                neighbor_frames: list[dict[str, Any]] = []
                if index > 0:
                    neighbor_frames = groups[index - 1][1]
                    candidates = neighbor_frames[-(self.max_core_frames_per_qa - 1):] + candidates
                elif index + 1 < len(groups):
                    neighbor_frames = groups[index + 1][1]
                    candidates = candidates + neighbor_frames[: self.max_core_frames_per_qa - 1]
            candidate_groups.append((group_id, self._dedupe_and_sort_core_frames(candidates)))
        return candidate_groups

    def _assigned_tasks_for_group(
        self,
        group_index: int,
        group: list[dict[str, Any]],
        task_support: Any = None,
    ) -> list[str]:
        if self.required_task_slots:
            start = group_index * self.qa_per_caption_group
            return [
                self.required_task_slots[(start + offset) % len(self.required_task_slots)]
                for offset in range(self.qa_per_caption_group)
            ]

        task_schedule = self._task_schedule_from_support(task_support, group)
        start = (
            0
            if self._has_task_support_items(task_support)
            else group_index * self.qa_per_caption_group
        )
        tasks = []
        for offset in range(self.qa_per_caption_group):
            schedule_index = (start + offset) % len(task_schedule)
            tasks.append(task_schedule[schedule_index])
        return tasks

    def _assigned_reasoning_axes_for_group(self, group_index: int) -> list[str | None]:
        if not self.required_reasoning_axis_slots:
            return [None for _ in range(self.qa_per_caption_group)]
        start = group_index * self.qa_per_caption_group
        return [
            self.required_reasoning_axis_slots[
                (start + offset) % len(self.required_reasoning_axis_slots)
            ]
            for offset in range(self.qa_per_caption_group)
        ]

    def _format_assigned_axis_rule(
        self,
        index: int,
        task: str,
        required_axis: str | None,
    ) -> str:
        allowed_axes = ", ".join(self._allowed_axes_for_task(task))
        line = f"{index}. task={task}; allowed_reasoning_axes={allowed_axes}"
        if required_axis:
            line = f"{line}; required_reasoning_axis={required_axis}"
        return line

    @staticmethod
    def _has_task_support_items(task_support: Any) -> bool:
        if not isinstance(task_support, dict):
            return False
        return any(
            isinstance(item, dict)
            for key in ("supported_tasks", "high_level_task_candidates")
            for item in task_support.get(key) or []
        )

    @staticmethod
    def _task_schedule_from_support(
        task_support: Any,
        group: list[dict[str, Any]],
    ) -> list[str]:
        if not isinstance(task_support, dict):
            return list(VIDEOESPRESSO_TASK_SCHEDULE)
        supported_items = VideoCotEvidenceAnnotationOperation._task_support_items(
            task_support.get("supported_tasks"),
            source="supported",
        )
        high_level_items = VideoCotEvidenceAnnotationOperation._task_support_items(
            task_support.get("high_level_task_candidates"),
            source="high_level_candidate",
        )
        candidate_items = supported_items + high_level_items
        if not candidate_items:
            return list(VIDEOESPRESSO_TASK_SCHEDULE)

        group_ids = {str(frame.get("core_frame_id") or "") for frame in group}
        overlapping_items = []
        for support_index, item in enumerate(candidate_items):
            task = canonicalize_videoespresso_task(item.get("task"))
            frame_ids = {
                str(frame_id)
                for frame_id in item.get("core_frame_ids") or []
                if str(frame_id)
            }
            overlap_count = len(frame_ids & group_ids)
            if overlap_count:
                overlapping_items.append((item, overlap_count, support_index))
        if overlapping_items:
            strongest_supported_rank = max(
                [
                    TASK_SUPPORT_LEVEL_RANK.get(
                        str(item.get("support_level") or "").lower(),
                        0,
                    )
                    for item, _overlap_count, _support_index in overlapping_items
                    if str(item.get("_source") or "") == "supported"
                ]
                or [0]
            )
            if strongest_supported_rank >= TASK_SUPPORT_LEVEL_RANK["medium"]:
                overlapping_items = [
                    value
                    for value in overlapping_items
                    if str(value[0].get("_source") or "") != "supported"
                    or TASK_SUPPORT_LEVEL_RANK.get(
                        str(value[0].get("support_level") or "").lower(),
                        0,
                    )
                    >= TASK_SUPPORT_LEVEL_RANK["medium"]
                ]
            overlapping_items = sorted(
                overlapping_items,
                key=lambda value: (
                    -value[1],
                    -TASK_SUPPORT_LEVEL_RANK.get(
                        str(value[0].get("support_level") or "").lower(),
                        0,
                    ),
                    0
                    if str(value[0].get("_source") or "") == "supported"
                    else 1,
                    value[2],
                ),
            )
            primary_tasks = VideoCotEvidenceAnnotationOperation._unique_tasks_from_ranked_items(
                overlapping_items,
                include_high_level=False,
            )
            high_level_tasks = VideoCotEvidenceAnnotationOperation._unique_tasks_from_ranked_items(
                overlapping_items,
                include_high_level=True,
            )
            return VideoCotEvidenceAnnotationOperation._interleave_high_level_tasks(
                primary_tasks,
                high_level_tasks,
            )

        supported_tasks = []
        for item in sorted(
            enumerate(candidate_items),
            key=lambda value: (
                -TASK_SUPPORT_LEVEL_RANK.get(
                    str(value[1].get("support_level") or "").lower(),
                    0,
                ),
                0
                if str(value[1].get("_source") or "") == "supported"
                else 1,
                value[0],
            ),
        ):
            task = canonicalize_videoespresso_task(item[1].get("task"))
            if task and task not in supported_tasks:
                supported_tasks.append(task)
        high_level_tasks = [
            task
            for task in supported_tasks
            if task in VIDEOESPRESSO_HIGH_LEVEL_TASKS
        ]
        return (
            VideoCotEvidenceAnnotationOperation._interleave_high_level_tasks(
                supported_tasks,
                high_level_tasks,
            )
            or list(VIDEOESPRESSO_TASK_SCHEDULE)
        )

    @staticmethod
    def _task_support_items(raw_items: Any, source: str) -> list[dict[str, Any]]:
        items = []
        for item in raw_items or []:
            if not isinstance(item, dict):
                continue
            task = canonicalize_videoespresso_task(item.get("task"))
            if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                continue
            normalized = dict(item)
            normalized["task"] = task
            normalized["_source"] = source
            items.append(normalized)
        return items

    @staticmethod
    def _unique_tasks_from_ranked_items(
        ranked_items: list[tuple[dict[str, Any], int, int]],
        include_high_level: bool,
    ) -> list[str]:
        tasks = []
        for item, _overlap_count, _support_index in ranked_items:
            task = canonicalize_videoespresso_task(item.get("task"))
            if not task or task in tasks:
                continue
            if include_high_level and task not in VIDEOESPRESSO_HIGH_LEVEL_TASKS:
                continue
            if not include_high_level and str(item.get("_source") or "") != "supported":
                continue
            tasks.append(task)
        if include_high_level:
            return tasks
        return tasks or [
            canonicalize_videoespresso_task(item.get("task"))
            for item, _overlap_count, _support_index in ranked_items
            if canonicalize_videoespresso_task(item.get("task"))
        ]

    @staticmethod
    def _interleave_high_level_tasks(
        primary_tasks: list[str],
        high_level_tasks: list[str],
    ) -> list[str]:
        ordered = []
        if primary_tasks:
            ordered.append(primary_tasks[0])
        for task in high_level_tasks:
            if task not in ordered:
                ordered.append(task)
                break
        for task in primary_tasks:
            if task not in ordered:
                ordered.append(task)
        for task in high_level_tasks:
            if task not in ordered:
                ordered.append(task)
        return ordered

    @staticmethod
    def _dedupe_and_sort_core_frames(
        core_frames: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        by_id = {}
        for frame in core_frames:
            frame_id = str(frame.get("core_frame_id") or "")
            if frame_id and frame_id not in by_id:
                by_id[frame_id] = frame
        return sorted(by_id.values(), key=core_frame_sort_key)

    @staticmethod
    def _is_shallow_question(question: str) -> bool:
        normalized = " ".join(question.lower().strip().split())
        if normalized.startswith(SHALLOW_QUESTION_PREFIXES):
            return True
        return " holding?" in normalized and normalized.startswith("what")

    @staticmethod
    def _task_axis_compatible(task: str, reasoning_axis: str) -> bool:
        return reasoning_axis in VIDEOESPRESSO_TASK_REASONING_AXES.get(task, set())

    @staticmethod
    def _allowed_axes_for_task(task: str) -> list[str]:
        allowed = VIDEOESPRESSO_TASK_REASONING_AXES.get(task, set())
        return [axis for axis in VIDEOESPRESSO_REASONING_AXES if axis in allowed]

    @staticmethod
    def _normalize_required_task_slots(raw_tasks: Any) -> list[str]:
        if raw_tasks is None:
            return []
        if isinstance(raw_tasks, str):
            values = [part.strip() for part in raw_tasks.split(",")]
        else:
            values = list(raw_tasks)
        tasks = []
        for value in values:
            task = canonicalize_videoespresso_task(value)
            if not task:
                continue
            if task not in VIDEOESPRESSO_TASK_TAXONOMY:
                raise ValueError(f"Unknown required_task_slots task: {task!r}.")
            if task not in tasks:
                tasks.append(task)
        return tasks

    @staticmethod
    def _normalize_required_reasoning_axis_slots(raw_axes: Any) -> list[str]:
        if raw_axes is None:
            return []
        if isinstance(raw_axes, str):
            values = [part.strip() for part in raw_axes.split(",")]
        else:
            values = list(raw_axes)
        axes = []
        for value in values:
            axis = str(value or "").strip()
            if not axis:
                continue
            if axis not in VIDEOESPRESSO_REASONING_AXES:
                raise ValueError(f"Unknown required_reasoning_axis_slots axis: {axis!r}.")
            axes.append(axis)
        return axes

    def _build_scaffold_and_evidence_units(
        self,
        qa_drafts: list[dict[str, Any]],
        core_frames_by_id: dict[str, dict[str, Any]],
        description_units: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        description_ids_by_sample_id = self._description_ids_by_sample_id(description_units)
        scaffold_units = []
        evidence_units = []
        for index, draft in enumerate(qa_drafts, start=1):
            selected_core_frames = [
                core_frames_by_id[frame_id]
                for frame_id in draft["source_core_frame_ids"]
            ]
            evidence_id = f"ev_{index:06d}"
            evidence_units.append(
                {
                    "evidence_unit_id": evidence_id,
                    "evidence_summary": draft["evidence_summary"],
                    "source_core_frame_ids": draft["source_core_frame_ids"],
                    "reasoning_steps": draft["reasoning_steps"],
                    "reasoning_axis": draft.get("reasoning_axis") or "",
                }
            )
            scaffold_units.append(
                {
                    "scaffold_id": f"scf_{index:06d}",
                    "scaffold_summary": draft["evidence_summary"],
                    "question": draft["question"],
                    "answer": draft["answer"],
                    "task": draft.get("task") or "Video Reasoning",
                    "reasoning_axis": draft.get("reasoning_axis") or "",
                    "source_qa_draft_ids": [draft["qa_draft_id"]],
                    "source_evidence_unit_ids": [evidence_id],
                    "source_description_ids": unique_preserve_order(
                        description_id
                        for frame in selected_core_frames
                        for description_id in description_ids_by_sample_id.get(
                            str(frame.get("source_sample_id") or ""),
                            [],
                        )
                    ),
                    "visual_evidence": [
                        {
                            "core_frame_id": frame["core_frame_id"],
                            "sample_id": str(frame.get("source_sample_id") or ""),
                            "frame_path": frame["frame_path"],
                            "timestamp_sec": frame.get("timestamp_sec"),
                            "frame_index": frame.get("frame_index"),
                            "caption": frame.get("caption") or "",
                            "reasoning_role": frame.get("reasoning_role") or "",
                        }
                        for frame in selected_core_frames
                    ],
                }
            )
        return scaffold_units, evidence_units

    @staticmethod
    def _description_ids_by_sample_id(
        description_units: list[dict[str, Any]],
    ) -> dict[str, list[str]]:
        values: dict[str, list[str]] = {}
        for unit in description_units or []:
            if not isinstance(unit, dict):
                continue
            unit_id = str(
                unit.get("description_unit_id") or unit.get("description_id") or unit.get("id") or ""
            ).strip()
            if not unit_id:
                continue
            anchor_refs = unit.get("anchor_refs") or {}
            sample_ids = [
                str(sample_id).strip()
                for sample_id in anchor_refs.get("sample_ids") or []
                if str(sample_id).strip()
            ]
            for sample_id in sample_ids:
                values.setdefault(sample_id, []).append(unit_id)
        return {key: unique_preserve_order(value) for key, value in values.items()}

    def _enrich_triplets_with_cot_evidence(
        self,
        qae_triplets: list[dict[str, Any]],
        qa_drafts: list[dict[str, Any]],
        core_frames_by_id: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        qa_by_id = {str(item["qa_draft_id"]): item for item in qa_drafts}
        reasoning_units = []
        for index, triplet in enumerate(qae_triplets, start=1):
            draft = qa_by_id.get(str(triplet.get("source_qa_draft_id") or ""))
            if not draft:
                continue
            selected_frames = [
                core_frames_by_id[frame_id]
                for frame_id in draft["source_core_frame_ids"]
            ]
            evidence_frame_paths = (
                ((triplet.get("evidence_refs") or {}).get("image") or {}).get("frame_paths")
                or [frame["frame_path"] for frame in selected_frames]
            )
            cot_evidence = {
                "source_core_frame_ids": draft["source_core_frame_ids"],
                "evidence_summary": draft["evidence_summary"],
                "reasoning_steps": draft["reasoning_steps"],
                "reasoning_axis": draft.get("reasoning_axis") or "",
                "evidence_frame_paths": evidence_frame_paths,
                "generated_by": self.llm_model,
            }
            triplet["cot_evidence"] = cot_evidence
            triplet["reasoning_steps"] = draft["reasoning_steps"]
            reasoning_units.append(
                {
                    "reasoning_unit_id": f"rsn_{index:06d}",
                    "target_triplet_id": str(triplet.get("triplet_id") or triplet.get("id") or ""),
                    "source_qa_draft_id": draft["qa_draft_id"],
                    **cot_evidence,
                }
            )
        return reasoning_units

    @staticmethod
    def _core_frame_groups(
        core_frames: list[dict[str, Any]],
    ) -> list[tuple[str, list[dict[str, Any]]]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        order = []
        for item in sorted(core_frames, key=core_frame_sort_key):
            group_id = str(item.get("caption_group_id") or "caption_group_000001")
            if group_id not in groups:
                groups[group_id] = []
                order.append(group_id)
            groups[group_id].append(item)
        return [(group_id, groups[group_id]) for group_id in order]


def core_frame_sort_key(item: dict[str, Any]) -> tuple[int, float, int]:
    try:
        core_rank = int(item.get("core_rank") or 0)
    except (TypeError, ValueError):
        core_rank = 0
    try:
        timestamp_sec = float(item.get("timestamp_sec") or 0.0)
    except (TypeError, ValueError):
        timestamp_sec = 0.0
    try:
        frame_index = int(item.get("frame_index") or 0)
    except (TypeError, ValueError):
        frame_index = 0
    return core_rank, timestamp_sec, frame_index


__all__ = [
    "DEFAULT_QWEN3_VL_MODEL_PATH",
    "VIDEOESPRESSO_REASONING_AXES",
    "VIDEOESPRESSO_TASK_ALIASES",
    "VIDEOESPRESSO_TASK_REASONING_AXES",
    "VIDEOESPRESSO_TASK_TAXONOMY",
    "VIDEOESPRESSO_QA_PROMPT",
    "VideoCotEvidenceAnnotationOperation",
    "canonicalize_videoespresso_task",
]

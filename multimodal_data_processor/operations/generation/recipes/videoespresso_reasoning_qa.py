from __future__ import annotations

from pathlib import Path
from typing import Any

from ....core.dataset import MultimodalDataset
from ...augmentation.video_core_frame_selection_operation import (
    DEFAULT_BGE_M3_MODEL_PATH,
    DEFAULT_DEEPSEEK_CONFIG_PATH,
)
from ...augmentation.videoespresso_caption_group_construction_operation import (
    CAPTION_GROUP_COMPACT_SCHEMA_VERSION,
    VideoEspressoCaptionGroupConstructionOperation,
)
from ...augmentation.videoespresso_qa_generation_filtering_operation import (
    VideoEspressoQaGenerationFilteringOperation,
)
from ...augmentation.videoespresso_multimodal_cot_evidence_annotation_operation import (
    VideoEspressoMultimodalCotEvidenceAnnotationOperation,
)
from ...augmentation.videoespresso_quality_scoring_operation import (
    VideoEspressoQualityScoringOperation,
)
from ...cleaning.videoespresso_quality_cleaning_operation import (
    VideoEspressoQualityCleaningOperation,
)
from ...augmentation.video_multigranularity_description_operation import (
    VideoMultigranularityDescriptionOperation,
)
from ...augmentation.video_partition_operation import VideoPartitionOperation
from ...augmentation.video_sampling_operation import VideoSamplingOperation
from ....utils.device import is_cuda_device, is_npu_device, resolve_torch_device
from ..synthetic_data_generation_params import (
    COMMON_LLM_PARAM_KEYS,
    LOCAL_VLM_PARAM_KEYS,
    VIDEO_DESCRIPTION_PARAM_KEYS,
)
from .base import BaseSyntheticRecipeExecutor


DEFAULT_QWEN3_VL_MODEL_PATH = "/data/llm_models/Qwen3-VL-4B-Instruct"


class VideoEspressoReasoningQaRecipeExecutor(BaseSyntheticRecipeExecutor):
    """VideoEspresso data-construction recipe with caption-group-first QA."""

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        raw_config = self.section_config("raw_video_prepare")
        caption_group_params = self._caption_group_construction_params(raw_config)
        dataset = self._prepare_caption_group_inputs(dataset)
        generator_model = self.resolve_generator_model(caption_group_params) or "caption_group_construction"
        if self._step_enabled_any(("qa_generation_filtering",), default=False):
            qa_params = self._qa_generation_filtering_params()
            qa_params.setdefault("generator_prompt_version", self.generator_prompt_version)
            dataset = VideoEspressoQaGenerationFilteringOperation(qa_params).execute(dataset)
            if self._step_enabled_any(
                ("multimodal_cot_evidence_annotation",),
                default=False,
            ):
                multimodal_cot_params = self._multimodal_cot_evidence_annotation_params()
                multimodal_cot_params.setdefault(
                    "generator_prompt_version",
                    self.generator_prompt_version,
                )
                dataset = VideoEspressoMultimodalCotEvidenceAnnotationOperation(
                    multimodal_cot_params
                ).execute(dataset)
            if self.step_enabled("quality_cleaning", default=False):
                dataset = VideoEspressoQualityCleaningOperation(
                    self._quality_cleaning_params()
                ).execute(dataset)
            if self.step_enabled("quality_scoring", default=False):
                dataset = VideoEspressoQualityScoringOperation(
                    self._quality_scoring_params()
                ).execute(dataset)
            return dataset
        return self._compact_caption_group_dataset(
            dataset,
            generator_model=generator_model,
            caption_embedding_model_path=str(
                caption_group_params.get("caption_embedding_model_path")
                or DEFAULT_BGE_M3_MODEL_PATH
            ),
        )

    def _step_enabled_any(self, keys: tuple[str, ...], default: bool) -> bool:
        for key in keys:
            config_key = f"{key}_enabled"
            if config_key in self.recipe_config:
                return bool(self.recipe_config[config_key])
        return default

    def _prepare_caption_group_inputs(self, dataset: MultimodalDataset) -> MultimodalDataset:
        raw_config = self.section_config("raw_video_prepare")
        video_key = raw_config.get("video_key") or self.params.get("video_key") or "video_path"
        partition_params = self._raw_video_step_params(raw_config, "partition_params")
        sampling_params = self._raw_video_step_params(raw_config, "sampling_params")
        description_params = self._raw_video_description_params(raw_config)
        caption_group_params = self._caption_group_construction_params(raw_config)

        partition_params.setdefault("video_key", video_key)
        partition_params.setdefault("partition_mode", "FIXED")
        partition_params.setdefault("chunk_duration_sec", raw_config.get("chunk_duration_sec", 5.0))
        partition_params.setdefault("min_segment_duration_sec", 0.1)

        sampling_params.setdefault("video_key", video_key)
        sampling_params.setdefault("sampling_mode", "UNIFORM")
        sampling_params.setdefault("target_fps", 2.0)
        sampling_params.setdefault("max_frames_per_segment", 6)
        sampling_params.setdefault("save_sample_frames", True)
        sampling_params.setdefault(
            "frame_output_dir",
            "data/videoespresso_caption_groups/sample_frames",
        )

        description_params.setdefault("output_key", "description_units")
        description_params.setdefault("result_key", "description_result")
        description_params.setdefault("append_to_existing", True)
        description_params.setdefault("description_modes", ["FRAME_DESCRIPTION"])
        description_params.setdefault("model_name", "local_qwen_vlm")
        description_params.setdefault("vlm_model_path", DEFAULT_QWEN3_VL_MODEL_PATH)
        description_params.setdefault("vlm_local_files_only", True)
        description_params.setdefault("local_files_only", description_params["vlm_local_files_only"])
        description_params.setdefault("vlm_max_new_tokens", 96)
        description_params.setdefault("max_new_tokens", description_params["vlm_max_new_tokens"])

        caption_group_params.setdefault("caption_embedding_model_path", DEFAULT_BGE_M3_MODEL_PATH)
        caption_group_params.setdefault("caption_group_size", 6)

        self._validate_qwen3_vl_model_path(description_params.get("vlm_model_path"))
        partition_op = VideoPartitionOperation(partition_params)
        sampling_op = VideoSamplingOperation(sampling_params)
        description_op = VideoMultigranularityDescriptionOperation(description_params)
        caption_group_op = VideoEspressoCaptionGroupConstructionOperation(caption_group_params)

        def prepare_row(row):
            row = dict(row)
            if row.get("caption_groups"):
                return row
            video_path = row.get(video_key) or row.get("video_path")
            self._ensure_video_path(video_path)
            self._ensure_video_metadata(row=row, video_path=video_path)

            if not row.get("segments"):
                partition_result = partition_op.partition(
                    video_path=video_path,
                    video_duration_sec=row.get("video_duration_sec"),
                    semantic_embeddings=row.get("semantic_embeddings"),
                    shot_scores=row.get("shot_scores"),
                    shot_fps=row.get("shot_fps"),
                )
                row["segments"] = partition_result["segments"]

            if not row.get("samples"):
                sampling_result = sampling_op.sample(
                    video_path=video_path,
                    segments=row.get("segments") or [],
                    semantic_frame_features=row.get("semantic_frame_features"),
                    video_fps=row.get("video_fps") or row.get("fps") or row.get("shot_fps"),
                )
                row["samples"] = sampling_result["samples"]

            if self._missing_frame_descriptions(row):
                description_result = description_op.describe_modes(
                    segments=row.get("segments") or [],
                    samples=row.get("samples") or [],
                    temporal_structures=None,
                    description_modes=["FRAME_DESCRIPTION"],
                    id_start=len(row.get("description_units") or []) + 1,
                )
                self._merge_description_result(row, description_result)

            caption_group_result = caption_group_op.construct(
                samples=row.get("samples") or [],
                description_units=row.get("description_units") or [],
            )
            row["caption_groups"] = caption_group_result["caption_groups"]
            row["caption_group_metrics"] = {
                "total_samples": caption_group_result["total_samples"],
                "total_captioned_frames": caption_group_result["total_captioned_frames"],
                "total_deduped_frames": caption_group_result["total_deduped_frames"],
                "total_caption_groups": caption_group_result["total_caption_groups"],
            }
            return row

        ray_map_kwargs = self._ray_map_kwargs(description_params, caption_group_params)
        if ray_map_kwargs:
            return MultimodalDataset(
                dataset.dataset.map(prepare_row, **ray_map_kwargs),
                dataset.modalities,
                dataset.validation_config,
                **dataset.kwargs,
            )
        return dataset.map(prepare_row)

    def _compact_caption_group_dataset(
        self,
        dataset: MultimodalDataset,
        generator_model: str,
        caption_embedding_model_path: str,
    ) -> MultimodalDataset:
        def compact_row(row):
            return self._build_compact_caption_group_row(
                row=dict(row),
                generator_model=generator_model,
                caption_embedding_model_path=caption_embedding_model_path,
            )

        return dataset.map(compact_row)

    def _build_compact_caption_group_row(
        self,
        row: dict[str, Any],
        generator_model: str,
        caption_embedding_model_path: str,
    ) -> dict[str, Any]:
        caption_groups = row.get("caption_groups") or []
        if not caption_groups:
            raise ValueError("VideoEspresso caption-group compact output requires caption_groups.")
        metrics = row.get("caption_group_metrics") or {}
        compact_caption_groups = [
            self._compact_caption_group_item(group)
            for group in sorted(
                caption_groups,
                key=lambda item: str(item.get("caption_group_id") or ""),
            )
        ]
        compact = {
            "schema_version": CAPTION_GROUP_COMPACT_SCHEMA_VERSION,
            "video": {
                "id": str(row.get("video_id") or row.get("id") or row.get("source_id") or ""),
                "path": str(row.get("video_path") or row.get("video_uri") or row.get("source_uri") or ""),
            },
            "generation": {
                "caption_group_model": generator_model,
                "caption_embedding_model_path": caption_embedding_model_path,
                "generator_prompt_version": self.generator_prompt_version,
            },
            "counts": {
                "samples": int(metrics.get("total_samples") or len(row.get("samples") or [])),
                "captioned_frames": int(
                    metrics.get("total_captioned_frames") or len(row.get("description_units") or [])
                ),
                "deduped_frames": int(
                    metrics.get("total_deduped_frames")
                    or sum(len(group.get("frames") or []) for group in compact_caption_groups)
                ),
                "caption_groups": int(metrics.get("total_caption_groups") or len(caption_groups)),
                "caption_group_frames": sum(
                    len(group.get("frames") or []) for group in compact_caption_groups
                ),
            },
            "caption_groups": compact_caption_groups,
        }
        self._validate_compact_caption_group_row(compact)
        return compact

    @staticmethod
    def _compact_caption_group_item(group: dict[str, Any]) -> dict[str, Any]:
        return {
            "caption_group_id": str(group.get("caption_group_id") or ""),
            "frames": [
                {
                    "caption_frame_id": str(frame.get("caption_frame_id") or ""),
                    "source_sample_id": str(frame.get("source_sample_id") or ""),
                    "segment_id": str(frame.get("segment_id") or ""),
                    "frame_index": int(frame.get("frame_index") or 0),
                    "timestamp_sec": float(frame.get("timestamp_sec") or 0.0),
                    "frame_path": str(frame.get("frame_path") or ""),
                    "caption": str(frame.get("caption") or ""),
                    "dedup_group_id": str(frame.get("dedup_group_id") or ""),
                }
                for frame in sorted(
                    group.get("frames") or [],
                    key=lambda item: (
                        str(item.get("segment_id") or ""),
                        float(item.get("timestamp_sec") or 0.0),
                        int(item.get("frame_index") or 0),
                    ),
                )
            ],
        }

    @staticmethod
    def _validate_compact_caption_group_row(row: dict[str, Any]) -> None:
        allowed_keys = {"schema_version", "video", "generation", "counts", "caption_groups"}
        if set(row) != allowed_keys:
            raise ValueError(
                "VideoEspresso caption-group compact schema must contain only "
                "schema_version, video, generation, counts, caption_groups."
            )
        if row.get("schema_version") != CAPTION_GROUP_COMPACT_SCHEMA_VERSION:
            raise ValueError(
                "VideoEspresso caption-group compact schema_version must be "
                f"{CAPTION_GROUP_COMPACT_SCHEMA_VERSION!r}."
            )
        caption_groups = row.get("caption_groups")
        if not isinstance(caption_groups, list) or not caption_groups:
            raise ValueError("VideoEspresso caption-group compact output requires caption_groups.")
        seen_group_ids = set()
        seen_frame_ids = set()
        for group in caption_groups:
            if not isinstance(group, dict):
                raise ValueError("Each compact caption group must be a dict.")
            group_id = str(group.get("caption_group_id") or "").strip()
            if not group_id:
                raise ValueError("Compact caption group is missing caption_group_id.")
            if group_id in seen_group_ids:
                raise ValueError(f"Duplicate compact caption_group_id: {group_id}")
            frames = group.get("frames")
            if not isinstance(frames, list) or not frames:
                raise ValueError(f"Compact caption group {group_id} requires non-empty frames.")
            for frame in frames:
                frame_id = str(frame.get("caption_frame_id") or "").strip()
                missing_fields = [
                    key
                    for key in ("caption_frame_id", "frame_path", "caption")
                    if not str(frame.get(key) or "").strip()
                ]
                if missing_fields:
                    raise ValueError(
                        "VideoEspresso compact caption frame is missing fields: "
                        f"{missing_fields}"
                    )
                if frame_id in seen_frame_ids:
                    raise ValueError(f"Duplicate compact caption_frame_id: {frame_id}")
                seen_frame_ids.add(frame_id)
            seen_group_ids.add(group_id)

    def _ray_map_kwargs(
        self,
        description_params: dict[str, Any],
        core_frame_params: dict[str, Any],
    ) -> dict[str, Any]:
        requested_devices = [
            description_params.get(
                "vlm_device_preference",
                description_params.get("device_preference", "auto"),
            ),
            core_frame_params.get("embedding_device_preference", "auto"),
        ]
        resolved_devices = [resolve_torch_device(value) for value in requested_devices]
        if any(is_npu_device(device) for device in resolved_devices):
            num_npus = self.params.get("ray_num_npus") or self.recipe_config.get("ray_num_npus")
            num_npus = 1 if num_npus is None else float(num_npus)
            return {"resources": {"NPU": num_npus}}
        if any(is_cuda_device(device) for device in resolved_devices):
            num_gpus = self.params.get("ray_num_gpus") or self.recipe_config.get("ray_num_gpus")
            num_gpus = 1 if num_gpus is None else float(num_gpus)
            return {"num_gpus": num_gpus}
        return {}

    def _raw_video_step_params(self, raw_config: dict[str, Any], key: str) -> dict[str, Any]:
        value = raw_config.get(key) or {}
        if not isinstance(value, dict):
            raise ValueError(f"recipe_config.raw_video_prepare.{key} must be a dict.")
        return dict(value)

    def _raw_video_description_params(self, raw_config: dict[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in ("description_params", "description"):
            value = self.recipe_config.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"recipe_config.{key} must be a dict.")
                params.update(value)

        raw_value = raw_config.get("description_params") or raw_config.get("description") or {}
        if not isinstance(raw_value, dict):
            raise ValueError("recipe_config.raw_video_prepare.description_params must be a dict.")
        params.update(raw_value)

        for key in VIDEO_DESCRIPTION_PARAM_KEYS + LOCAL_VLM_PARAM_KEYS:
            if key in self.recipe_config and key not in params:
                params[key] = self.recipe_config[key]
            if key in self.params and key not in params:
                params[key] = self.params[key]

        if "vlm_local_files_only" in params and "local_files_only" not in params:
            params["local_files_only"] = params["vlm_local_files_only"]
        if "vlm_device_preference" in params and "device_preference" not in params:
            params["device_preference"] = params["vlm_device_preference"]
        if "vlm_max_new_tokens" in params and "max_new_tokens" not in params:
            params["max_new_tokens"] = params["vlm_max_new_tokens"]
        return params

    def _caption_group_construction_params(self, raw_config: dict[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in ("caption_group_construction_params", "caption_group_construction"):
            value = self.recipe_config.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"recipe_config.{key} must be a dict.")
                params.update(value)

        raw_value = (
            raw_config.get("caption_group_construction_params")
            or raw_config.get("caption_group_construction")
            or {}
        )
        if not isinstance(raw_value, dict):
            raise ValueError(
                "recipe_config.raw_video_prepare.caption_group_construction_params "
                "must be a dict."
            )
        params.update(raw_value)

        for key in (
            "caption_embedding_model_path",
            "embedding_device_preference",
            "embedding_max_length",
            "dedup_similarity_threshold",
            "caption_group_size",
        ):
            if key in self.recipe_config and key not in params:
                params[key] = self.recipe_config[key]
            if key in self.params and key not in params:
                params[key] = self.params[key]
        return params

    def _qa_generation_filtering_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in (
            "qa_generation_filtering_params",
            "qa_generation_filtering",
        ):
            value = self.recipe_config.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"recipe_config.{key} must be a dict.")
                params.update(value)

        allowed_keys = set(
            COMMON_LLM_PARAM_KEYS
            + (
                "caption_groups_key",
                "compact_schema_version",
                "generator_prompt_version",
                "qa_per_caption_group",
                "qa_candidate_multiplier",
                "qa_json_retry_count",
                "filter_json_retry_count",
                "required_task_slots",
                "required_reasoning_axis_slots",
                "max_tokens",
            )
        )
        params = {key: value for key, value in params.items() if key in allowed_keys}
        for key in allowed_keys:
            if key in self.recipe_config and key not in params:
                params[key] = self.recipe_config[key]
            if key in self.params and key not in params:
                params[key] = self.params[key]
        params.setdefault("qa_per_caption_group", 3)
        params.setdefault("qa_candidate_multiplier", 2)
        params.setdefault("llm_config_path", DEFAULT_DEEPSEEK_CONFIG_PATH)
        return params

    def _cot_evidence_annotation_params(self) -> dict[str, Any]:
        """Return the legacy Step 2 configuration contract.

        Step 2 is now implemented by QA generation/filtering, but callers and
        older configs still use the original CoT evidence annotation name.
        Keep the compatibility boundary explicit while both names are in use.
        """
        return self._qa_generation_filtering_params()

    def _multimodal_cot_evidence_annotation_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in (
            "multimodal_cot_evidence_annotation_params",
            "multimodal_cot_evidence_annotation",
        ):
            value = self.recipe_config.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"recipe_config.{key} must be a dict.")
                params.update(value)

        for key in (
            COMMON_LLM_PARAM_KEYS
            + (
                "caption_groups_key",
                "grounding_dino_model_path",
                "clip_model_path",
                "temporal_embedding_model_path",
                "device_preference",
                "grounding_threshold",
                "grounding_text_threshold",
                "clip_min_score",
                "max_selected_captions",
                "max_key_items",
                "max_boxes_per_item",
                "embedding_max_length",
                "require_all_source_frames_in_cot",
            )
        ):
            if key in self.recipe_config and key not in params:
                params[key] = self.recipe_config[key]
            if key in self.params and key not in params:
                params[key] = self.params[key]
        params.setdefault("llm_config_path", DEFAULT_DEEPSEEK_CONFIG_PATH)
        return params

    def _quality_scoring_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in ("quality_scoring_params", "videoespresso_quality_scoring"):
            value = self.recipe_config.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"recipe_config.{key} must be a dict.")
                params.update(value)

        for key in (
            "input_stage",
            "caption_copy_threshold",
            "clip_min_score",
            "temporal_min_score",
            "min_task_diversity",
            "min_reasoning_axis_diversity",
        ):
            if key in self.recipe_config and key not in params:
                params[key] = self.recipe_config[key]
            if key in self.params and key not in params:
                params[key] = self.params[key]
        return params

    def _quality_cleaning_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in ("quality_cleaning_params", "videoespresso_quality_cleaning"):
            value = self.recipe_config.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"recipe_config.{key} must be a dict.")
                params.update(value)

        for key in ("reject_issue_codes", "quality_scoring_params", "report_key"):
            if key in self.recipe_config and key not in params:
                params[key] = self.recipe_config[key]
            if key in self.params and key not in params:
                params[key] = self.params[key]
        return params

    @staticmethod
    def _ensure_video_path(video_path: Any) -> None:
        if not video_path or not Path(str(video_path)).is_file():
            raise FileNotFoundError(
                f"VideoEspresso core-frame input video not found: {video_path}"
            )

    @staticmethod
    def _ensure_video_metadata(row: dict[str, Any], video_path: Any) -> None:
        try:
            from ....utils.lazy_imports import get_cv2_backend
        except ImportError as exc:
            raise ImportError("OpenCV is required for VideoEspresso core-frame video metadata.") from exc

        cv2_backend = get_cv2_backend()
        capture = cv2_backend.VideoCapture(str(video_path))
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise ValueError(f"Cannot open VideoEspresso core-frame input video: {video_path}")
        try:
            fps = float(capture.get(cv2_backend.CAP_PROP_FPS) or 0.0)
            frame_count = int(capture.get(cv2_backend.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            capture.release()

        if fps <= 0 or frame_count <= 0:
            raise ValueError(
                "Cannot resolve VideoEspresso core-frame video metadata: "
                f"{video_path}"
            )
        row.setdefault("video_fps", fps)
        row.setdefault("video_duration_sec", frame_count / fps)

    @staticmethod
    def _missing_frame_descriptions(row: dict[str, Any]) -> bool:
        sample_ids = {
            str(sample.get("sample_id") or sample.get("id") or "")
            for sample in row.get("samples") or []
        }
        described_sample_ids = set()
        for unit in row.get("description_units") or []:
            if not isinstance(unit, dict):
                continue
            mode = str(unit.get("description_mode") or "").strip().upper()
            granularity = str(unit.get("granularity") or "").strip().lower()
            if mode != "FRAME_DESCRIPTION" and granularity != "frame":
                continue
            anchor_refs = unit.get("anchor_refs") or {}
            described_sample_ids.update(str(value) for value in anchor_refs.get("sample_ids") or [])
        return bool(sample_ids - described_sample_ids)

    @staticmethod
    def _merge_description_result(
        row: dict[str, Any],
        description_result: dict[str, Any],
    ) -> None:
        existing_units = list(row.get("description_units") or [])
        generated_units = list(description_result.get("description_units") or [])
        row["description_units"] = existing_units + generated_units
        results = list(row.get("description_results") or [])
        results.extend(description_result.get("description_results") or [])
        row["description_results"] = results
        row["description_result"] = {
            "description_mode": "FRAME_DESCRIPTION",
            "description_modes": ["FRAME_DESCRIPTION"],
            "description_results": results,
            "global_metrics": {
                "total_description_units": len(row["description_units"]),
                "total_frame_description_units": sum(
                    1
                    for unit in row["description_units"]
                    if str(unit.get("description_mode") or "").upper() == "FRAME_DESCRIPTION"
                ),
            },
        }
        row["description_mode"] = "FRAME_DESCRIPTION"
        row["description_modes"] = ["FRAME_DESCRIPTION"]
        row["description_metrics"] = row["description_result"]["global_metrics"]

    @staticmethod
    def _validate_qwen3_vl_model_path(model_path: Any) -> None:
        path = Path(str(model_path or ""))
        has_weights = any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").is_file()
        required = [
            path / "config.json",
            path / "tokenizer_config.json",
            path / "preprocessor_config.json",
        ]
        if not path.is_dir() or not has_weights or any(not item.is_file() for item in required):
            raise FileNotFoundError(f"Qwen3-VL model files missing: {model_path}")

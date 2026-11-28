from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .video_augmentation_operator import VideoAugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.device import resolve_torch_device
from ...utils.llm_api_config import (
    OpenAICompatibleConfig,
    create_openai_compatible_client,
    load_openai_compatible_config,
)
from ...utils.local_qwen_vlm_client import extract_json_object


DEFAULT_BGE_M3_MODEL_PATH = (
    "/data/llm_models/models--BAAI--bge-m3/"
    "snapshots/5617a9f61b028005a4858fdac845db406aefb181"
)
DEFAULT_DEEPSEEK_CONFIG_PATH = "/data/wenjt/vid-ops/config/deepseek_v4_flash.env"


class VideoCoreFrameSelectionOperation(VideoAugmentationOperation):
    """Discover VideoEspresso-style core frames from frame captions."""

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "基于帧 caption、BGE-M3 caption embedding 和 DeepSeek 选择视频 core frames",
        "params": {
            "samples_key": {"type": "string", "required": False, "default": "samples"},
            "description_units_key": {
                "type": "string",
                "required": False,
                "default": "description_units",
            },
            "output_key": {"type": "string", "required": False, "default": "core_frames"},
            "result_key": {
                "type": "string",
                "required": False,
                "default": "core_frame_result",
            },
            "frame_path_key": {"type": "string", "required": False, "default": "frame_path"},
            "caption_embedding_model_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_BGE_M3_MODEL_PATH,
            },
            "embedding_device_preference": {
                "type": "string",
                "required": False,
                "default": "auto",
            },
            "embedding_max_length": {"type": "integer", "required": False, "default": 512},
            "dedup_similarity_threshold": {
                "type": "number",
                "required": False,
                "default": 0.96,
            },
            "caption_group_size": {"type": "integer", "required": False, "default": 15},
            "min_core_frames_per_group": {
                "type": "integer",
                "required": False,
                "default": 2,
            },
            "max_core_frames_per_group": {
                "type": "integer",
                "required": False,
                "default": 3,
            },
            "llm_config_path": {
                "type": "string",
                "required": False,
                "default": DEFAULT_DEEPSEEK_CONFIG_PATH,
            },
            "llm_base_url": {"type": "string", "required": False, "default": None},
            "llm_api_key": {"type": "string", "required": False, "default": None},
            "llm_model": {
                "type": "string",
                "required": False,
                "default": None,
            },
            "temperature": {"type": "number", "required": False, "default": 0.0},
            "max_tokens": {"type": "integer", "required": False, "default": 1600},
            "selector_json_retry_count": {
                "type": "integer",
                "required": False,
                "default": 1,
            },
        },
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        super().__init__(params)
        self.samples_key = self.params.get("samples_key", "samples")
        self.description_units_key = self.params.get(
            "description_units_key",
            "description_units",
        )
        self.output_key = self.params.get("output_key", "core_frames")
        self.result_key = self.params.get("result_key", "core_frame_result")
        self.frame_path_key = self.params.get("frame_path_key", "frame_path")
        self.caption_embedding_model_path = str(
            self.params.get("caption_embedding_model_path") or DEFAULT_BGE_M3_MODEL_PATH
        )
        self.embedding_device_preference = self.params.get("embedding_device_preference", "auto")
        self.embedding_max_length = int(self.params.get("embedding_max_length", 512))
        self.dedup_similarity_threshold = float(
            self.params.get("dedup_similarity_threshold", 0.96)
        )
        self.caption_group_size = int(self.params.get("caption_group_size", 15))
        self.min_core_frames_per_group = int(self.params.get("min_core_frames_per_group", 2))
        self.max_core_frames_per_group = int(self.params.get("max_core_frames_per_group", 3))
        self.llm_config_path = str(
            self.params.get("llm_config_path") or DEFAULT_DEEPSEEK_CONFIG_PATH
        )
        self.llm_base_url = self.params.get("llm_base_url")
        self.llm_api_key = self.params.get("llm_api_key")
        self.llm_model = self.params.get("llm_model")
        self.temperature = float(self.params.get("temperature", 0.0))
        self.max_tokens = int(self.params.get("max_tokens", 1600))
        self.selector_json_retry_count = max(
            0,
            int(self.params.get("selector_json_retry_count", 1)),
        )
        self._tokenizer = None
        self._embedding_model = None
        self._torch = None
        self._embedding_device = None
        self._llm_client = None
        self._llm_api_config = self._resolve_deepseek_api_config()

        if self.caption_group_size <= 0:
            raise ValueError("caption_group_size must be positive.")
        if self.min_core_frames_per_group <= 0:
            raise ValueError("min_core_frames_per_group must be positive.")
        if self.max_core_frames_per_group <= 0:
            raise ValueError("max_core_frames_per_group must be positive.")
        if self.min_core_frames_per_group > self.max_core_frames_per_group:
            raise ValueError("min_core_frames_per_group must be <= max_core_frames_per_group.")
        if not 0.0 <= self.dedup_similarity_threshold <= 1.0:
            raise ValueError("dedup_similarity_threshold must be between 0 and 1.")
        self._validate_bge_m3_model_path()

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
                    "DeepSeek selector requires llm_base_url, llm_api_key, "
                    "and llm_model=deepseek-v4-flash, or a complete "
                    f"llm_config_path={self.llm_config_path}."
                ) from exc

        if not config.base_url or not config.api_key or config.model != "deepseek-v4-flash":
            raise ValueError(
                "DeepSeek selector requires llm_base_url, llm_api_key, "
                "and llm_model=deepseek-v4-flash."
            )
        self.llm_base_url = config.base_url
        self.llm_api_key = config.api_key
        self.llm_model = config.model
        return config

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        def select_row(row):
            row = dict(row)
            result = self.select(
                samples=row.get(self.samples_key) or [],
                description_units=row.get(self.description_units_key) or [],
            )
            row[self.output_key] = result["core_frames"]
            row[self.result_key] = result
            row["core_frame_metrics"] = {
                "total_samples": result["total_samples"],
                "total_captioned_frames": result["total_captioned_frames"],
                "total_deduped_frames": result["total_deduped_frames"],
                "total_caption_groups": result["total_caption_groups"],
                "total_core_frames": result["total_core_frames"],
            }
            return row

        return dataset.map(select_row)

    def select(
        self,
        samples: list[dict[str, Any]],
        description_units: list[dict[str, Any]],
    ) -> dict[str, Any]:
        caption_records = self._build_caption_records(samples, description_units)
        embeddings = self._embed_captions([record["caption"] for record in caption_records])
        deduped_records = self._deduplicate_caption_records(caption_records, embeddings)
        caption_groups = self._caption_groups(deduped_records)
        core_frames: list[dict[str, Any]] = []
        selector_json_retry_count = max(
            0,
            int(getattr(self, "selector_json_retry_count", 1)),
        )

        for group_index, group in enumerate(caption_groups, start=1):
            last_error: str | None = None
            for retry_index in range(selector_json_retry_count + 1):
                try:
                    payload = self._call_deepseek_selector(
                        group_index=group_index,
                        group=group,
                        retry_error=last_error,
                    )
                    selected_indices = self._validate_selector_payload(
                        payload=payload,
                        group_size=len(group),
                    )
                    break
                except ValueError as exc:
                    last_error = str(exc)
                    if retry_index >= selector_json_retry_count:
                        raise ValueError(
                            "DeepSeek selector failed validation for "
                            f"caption_group={group_index} after "
                            f"{selector_json_retry_count + 1} attempt(s): "
                            f"{last_error}"
                        ) from exc
            selection_reasons = payload["selection_reasons"]
            reasoning_roles = payload["reasoning_roles"]
            for rank_in_group, selected_index in enumerate(selected_indices, start=1):
                record = group[selected_index - 1]
                global_rank = len(core_frames) + 1
                core_frames.append(
                    {
                        "core_frame_id": f"core_{global_rank:06d}",
                        "source_sample_id": record["source_sample_id"],
                        "segment_id": record["segment_id"],
                        "frame_index": record["frame_index"],
                        "timestamp_sec": record["timestamp_sec"],
                        "frame_path": record["frame_path"],
                        "caption": record["caption"],
                        "caption_group_id": record["caption_group_id"],
                        "dedup_group_id": record["dedup_group_id"],
                        "core_rank": global_rank,
                        "core_score": round(1.0 / rank_in_group, 6),
                        "selection_reason": str(selection_reasons[str(selected_index)]).strip(),
                        "reasoning_role": str(reasoning_roles[str(selected_index)]).strip(),
                        "selected_by": self.llm_model,
                    }
                )

        return {
            "total_samples": len(samples or []),
            "total_captioned_frames": len(caption_records),
            "total_deduped_frames": len(deduped_records),
            "total_caption_groups": len(caption_groups),
            "total_core_frames": len(core_frames),
            "caption_embedding_model_path": self.caption_embedding_model_path,
            "llm_model": self.llm_model,
            "core_frames": core_frames,
        }

    def _validate_bge_m3_model_path(self) -> None:
        model_path = Path(self.caption_embedding_model_path)
        has_weights = (model_path / "pytorch_model.bin").is_file() or any(
            model_path.glob("*.safetensors")
        )
        required_files = [
            model_path / "config.json",
            model_path / "tokenizer_config.json",
        ]
        if not model_path.is_dir() or not has_weights or any(
            not item.is_file() for item in required_files
        ):
            raise FileNotFoundError(
                f"BGE-M3 embedding model files missing: {self.caption_embedding_model_path}"
            )

    def _build_caption_records(
        self,
        samples: list[dict[str, Any]],
        description_units: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not samples or not description_units:
            raise ValueError("Missing frame captions for core-frame selection.")

        captions_by_sample_id: dict[str, str] = {}
        for unit in description_units:
            if not isinstance(unit, dict):
                continue
            if not self._is_frame_description_unit(unit):
                continue
            text = str(unit.get("description_text") or unit.get("caption") or "").strip()
            if not text:
                continue
            sample_ids = self._description_sample_ids(unit)
            for sample_id in sample_ids:
                captions_by_sample_id.setdefault(sample_id, text)

        records = []
        missing_caption_sample_ids = []
        for sample in sorted(samples or [], key=self._sample_sort_key):
            sample_id = str(sample.get("sample_id") or sample.get("id") or "").strip()
            if not sample_id:
                raise ValueError("Video sample is missing sample_id for core-frame selection.")
            caption = captions_by_sample_id.get(sample_id)
            if not caption:
                missing_caption_sample_ids.append(sample_id)
                continue
            frame_path = str(sample.get(self.frame_path_key) or "").strip()
            if not frame_path:
                raise ValueError(f"Missing frame_path for sample_id={sample_id}.")
            if not Path(frame_path).is_file():
                raise FileNotFoundError(
                    f"VideoEspresso core-frame sample frame not found: {frame_path}"
                )
            records.append(
                {
                    "source_sample_id": sample_id,
                    "segment_id": str(sample.get("segment_id") or ""),
                    "frame_index": int(sample.get("frame_index") or 0),
                    "timestamp_sec": float(sample.get("timestamp_sec") or 0.0),
                    "frame_path": frame_path,
                    "caption": caption,
                }
            )

        if missing_caption_sample_ids or not records:
            raise ValueError(
                "Missing frame captions for core-frame selection. "
                f"sample_ids={missing_caption_sample_ids}"
            )
        return records

    @staticmethod
    def _is_frame_description_unit(unit: dict[str, Any]) -> bool:
        mode = str(unit.get("description_mode") or "").strip().upper()
        granularity = str(unit.get("granularity") or "").strip().lower()
        scope = str(unit.get("description_scope") or "")
        return mode == "FRAME_DESCRIPTION" or granularity == "frame" or scope.startswith("sample:")

    @staticmethod
    def _description_sample_ids(unit: dict[str, Any]) -> list[str]:
        sample_ids = []
        anchor_refs = unit.get("anchor_refs") or {}
        for sample_id in anchor_refs.get("sample_ids") or []:
            sample_ids.append(str(sample_id))
        scope = str(unit.get("description_scope") or "")
        if scope.startswith("sample:"):
            sample_ids.append(scope.split(":", 1)[1])
        return [value for value in dict.fromkeys(sample_ids) if value]

    @staticmethod
    def _sample_sort_key(sample: dict[str, Any]) -> tuple[str, float, int, str]:
        return (
            str(sample.get("segment_id") or ""),
            float(sample.get("timestamp_sec") or 0.0),
            int(sample.get("frame_index") or 0),
            str(sample.get("sample_id") or sample.get("id") or ""),
        )

    def _embed_captions(self, captions: list[str]) -> list[list[float]]:
        if not captions:
            raise ValueError("Missing frame captions for core-frame selection.")
        tokenizer, model, torch, device = self._load_embedding_components()
        encoded = tokenizer(
            captions,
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
        return embeddings.detach().cpu().tolist()

    def _load_embedding_components(self):
        if self._tokenizer is None or self._embedding_model is None or self._torch is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for BGE-M3 caption embedding."
                ) from exc

            device = resolve_torch_device(self.embedding_device_preference)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.caption_embedding_model_path,
                local_files_only=True,
            )
            self._embedding_model = AutoModel.from_pretrained(
                self.caption_embedding_model_path,
                local_files_only=True,
            )
            self._embedding_model.to(device)
            self._embedding_model.eval()
            self._torch = torch
            self._embedding_device = device
        return self._tokenizer, self._embedding_model, self._torch, self._embedding_device

    def _deduplicate_caption_records(
        self,
        caption_records: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        deduped_records: list[dict[str, Any]] = []
        for record, embedding in zip(caption_records, embeddings):
            group_id = None
            for group in groups:
                if cosine_similarity(embedding, group["embedding"]) >= self.dedup_similarity_threshold:
                    group_id = group["dedup_group_id"]
                    group["members"].append(record["source_sample_id"])
                    break
            if group_id is None:
                group_id = f"dedup_{len(groups) + 1:06d}"
                groups.append(
                    {
                        "dedup_group_id": group_id,
                        "embedding": embedding,
                        "members": [record["source_sample_id"]],
                    }
                )
                deduped_record = dict(record)
                deduped_record["dedup_group_id"] = group_id
                deduped_records.append(deduped_record)
        return deduped_records

    def _caption_groups(self, deduped_records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        groups = []
        for start in range(0, len(deduped_records), self.caption_group_size):
            group = []
            caption_group_id = f"caption_group_{len(groups) + 1:06d}"
            for record in deduped_records[start : start + self.caption_group_size]:
                grouped_record = dict(record)
                grouped_record["caption_group_id"] = caption_group_id
                group.append(grouped_record)
            groups.append(group)
        return groups

    def _call_deepseek_selector(
        self,
        group_index: int,
        group: list[dict[str, Any]],
        retry_error: str | None = None,
    ) -> dict[str, Any]:
        client = self._resolve_llm_client()
        messages = [
            {
                "role": "system",
                "content": (
                    "You select VideoEspresso-style core frames for video reasoning data. "
                    "Return only one JSON object."
                ),
            },
            {
                "role": "user",
                "content": self._build_selector_prompt(
                    group_index=group_index,
                    group=group,
                    retry_error=retry_error,
                ),
            },
        ]
        response = client.chat(
            messages=messages,
            model=self.llm_model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content or ""
        payload = extract_json_object(content)
        if payload is None:
            raise ValueError(
                f"DeepSeek selector returned invalid core-frame JSON: {content[:300]!r}"
            )
        return payload

    def _resolve_llm_client(self):
        if self._llm_client is None:
            self._llm_client = create_openai_compatible_client(
                config=self._llm_api_config
            )
        return self._llm_client

    def _build_selector_prompt(
        self,
        group_index: int,
        group: list[dict[str, Any]],
        retry_error: str | None = None,
    ) -> str:
        min_count = min(
            self.min_core_frames_per_group,
            self.max_core_frames_per_group,
            len(group),
        )
        candidate_lines = []
        for index, record in enumerate(group, start=1):
            candidate_lines.append(
                (
                    f"{index}. sample_id={record['source_sample_id']}; "
                    f"segment_id={record['segment_id']}; "
                    f"timestamp_sec={record['timestamp_sec']:.3f}; "
                    f"frame_index={record['frame_index']}; "
                    f"caption={record['caption']}"
                )
            )
        retry_instruction = ""
        if retry_error:
            retry_instruction = (
                "\nPrevious output failed validation: "
                f"{retry_error}\n"
                "Regenerate the full JSON object. Do not return commentary. "
                f"selected_caption_indices must contain at least {min_count} "
                f"and at most {self.max_core_frames_per_group} unique candidate numbers "
                "from the candidate list.\n"
            )
        return (
            "Select a coverage-oriented set of core frames that preserves visible "
            "state changes, interactions, setup, and outcome evidence for downstream "
            "reasoning QA.\n"
            f"Caption group: {group_index}\n"
            f"Select between {min_count} and {self.max_core_frames_per_group} candidates.\n"
            "Prefer temporal coverage over minimality when distinct visual states are present. "
            "Avoid black screens, near-duplicates, title cards, or purely transitional frames "
            "unless they are necessary for reasoning.\n"
            "Candidates:\n"
            + "\n".join(candidate_lines)
            + "\n\nReturn JSON with exactly these fields:\n"
            "{\n"
            '  "group_summary": "short summary",\n'
            '  "selected_caption_indices": [1, 2],\n'
            '  "selection_reasons": {"1": "why this frame is core"},\n'
            '  "reasoning_roles": {"1": "setup|state_change|outcome|evidence"}\n'
            "}\n"
            "selected_caption_indices must use the candidate numbers above. "
            "Keep group_summary and each selection_reason short."
            + retry_instruction
        )

    def _validate_selector_payload(
        self,
        payload: dict[str, Any],
        group_size: int,
    ) -> list[int]:
        try:
            raw_indices = payload["selected_caption_indices"]
            selection_reasons = payload["selection_reasons"]
            reasoning_roles = payload["reasoning_roles"]
        except KeyError as exc:
            raise ValueError(
                f"DeepSeek selector returned invalid core-frame JSON: missing {exc.args[0]}"
            ) from exc

        if not isinstance(raw_indices, list) or not raw_indices:
            raise ValueError(
                "DeepSeek selector returned invalid core-frame JSON: "
                "selected_caption_indices must be a non-empty list"
            )
        if len(raw_indices) > self.max_core_frames_per_group:
            raise ValueError(
                "DeepSeek selector returned invalid core-frame JSON: "
                "selected_caption_indices exceeds max_core_frames_per_group"
            )
        min_count = min(
            self.min_core_frames_per_group,
            self.max_core_frames_per_group,
            group_size,
        )
        if len(raw_indices) < min_count:
            raise ValueError(
                "DeepSeek selector returned invalid core-frame JSON: "
                "selected_caption_indices below min_core_frames_per_group"
            )
        if not isinstance(selection_reasons, dict) or not isinstance(reasoning_roles, dict):
            raise ValueError(
                "DeepSeek selector returned invalid core-frame JSON: "
                "selection_reasons and reasoning_roles must be objects"
            )

        selected_indices = []
        for raw_index in raw_indices:
            try:
                selected_index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "DeepSeek selector returned invalid core-frame JSON: "
                    f"invalid selected index {raw_index!r}"
                ) from exc
            if selected_index < 1 or selected_index > group_size:
                raise ValueError(
                    "DeepSeek selector returned invalid core-frame JSON: "
                    f"selected index out of range {selected_index}"
                )
            if selected_index in selected_indices:
                raise ValueError(
                    "DeepSeek selector returned invalid core-frame JSON: "
                    f"duplicate selected index {selected_index}"
                )
            if not str(selection_reasons.get(str(selected_index)) or "").strip():
                raise ValueError(
                    "DeepSeek selector returned invalid core-frame JSON: "
                    f"missing selection_reason for index {selected_index}"
                )
            if not str(reasoning_roles.get(str(selected_index)) or "").strip():
                raise ValueError(
                    "DeepSeek selector returned invalid core-frame JSON: "
                    f"missing reasoning_role for index {selected_index}"
                )
            selected_indices.append(selected_index)
        return selected_indices


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return float(sum(float(a) * float(b) for a, b in zip(left, right)))

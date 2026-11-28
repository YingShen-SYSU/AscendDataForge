from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .video_augmentation_operator import VideoAugmentationOperation
from .video_core_frame_selection_operation import DEFAULT_BGE_M3_MODEL_PATH, cosine_similarity
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.device import resolve_torch_device


CAPTION_GROUP_COMPACT_SCHEMA_VERSION = "videoespresso_caption_groups_compact_v1"


class VideoEspressoCaptionGroupConstructionOperation(VideoAugmentationOperation):
    """Build VideoEspresso-style deduped caption groups from sampled frame captions."""

    operation_type = OperationType.AUGMENTATION

    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "Build deduped VideoEspresso caption groups before QA generation.",
        "params": {
            "samples_key": {"type": "string", "required": False, "default": "samples"},
            "description_units_key": {
                "type": "string",
                "required": False,
                "default": "description_units",
            },
            "output_key": {"type": "string", "required": False, "default": "caption_groups"},
            "result_key": {
                "type": "string",
                "required": False,
                "default": "caption_group_result",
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
        },
    }

    def __init__(self, params: Optional[dict[str, Any]] = None):
        super().__init__(params)
        self.samples_key = self.params.get("samples_key", "samples")
        self.description_units_key = self.params.get("description_units_key", "description_units")
        self.output_key = self.params.get("output_key", "caption_groups")
        self.result_key = self.params.get("result_key", "caption_group_result")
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
        self._tokenizer = None
        self._embedding_model = None
        self._torch = None
        self._embedding_device = None

        if self.caption_group_size <= 0:
            raise ValueError("caption_group_size must be positive.")
        if self.embedding_max_length <= 0:
            raise ValueError("embedding_max_length must be positive.")

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        def construct_row(row):
            row = dict(row)
            result = self.construct(
                samples=row.get(self.samples_key) or [],
                description_units=row.get(self.description_units_key) or [],
            )
            row[self.output_key] = result["caption_groups"]
            row[self.result_key] = result
            row["caption_group_metrics"] = {
                "total_samples": result["total_samples"],
                "total_captioned_frames": result["total_captioned_frames"],
                "total_deduped_frames": result["total_deduped_frames"],
                "total_caption_groups": result["total_caption_groups"],
            }
            return row

        return dataset.map(construct_row)

    def construct(
        self,
        samples: list[dict[str, Any]],
        description_units: list[dict[str, Any]],
    ) -> dict[str, Any]:
        caption_records = self._build_caption_records(samples, description_units)
        embeddings = self._embed_captions([record["caption"] for record in caption_records])
        deduped_records = self._deduplicate_caption_records(caption_records, embeddings)
        caption_groups = self._caption_groups(deduped_records)
        return {
            "total_samples": len(samples or []),
            "total_captioned_frames": len(caption_records),
            "total_deduped_frames": len(deduped_records),
            "total_caption_groups": len(caption_groups),
            "caption_embedding_model_path": self.caption_embedding_model_path,
            "caption_groups": caption_groups,
        }

    def _build_caption_records(
        self,
        samples: list[dict[str, Any]],
        description_units: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not samples or not description_units:
            raise ValueError("Missing frame captions for VideoEspresso caption grouping.")

        captions_by_sample_id: dict[str, str] = {}
        for unit in description_units:
            if not isinstance(unit, dict) or not self._is_frame_description_unit(unit):
                continue
            text = str(unit.get("description_text") or unit.get("caption") or "").strip()
            if not text:
                continue
            for sample_id in self._description_sample_ids(unit):
                captions_by_sample_id.setdefault(sample_id, text)

        records = []
        missing_caption_sample_ids = []
        for sample in sorted(samples or [], key=self._sample_sort_key):
            sample_id = str(sample.get("sample_id") or sample.get("id") or "").strip()
            if not sample_id:
                raise ValueError("Video sample is missing sample_id for caption grouping.")
            caption = captions_by_sample_id.get(sample_id)
            if not caption:
                missing_caption_sample_ids.append(sample_id)
                continue
            frame_path = str(sample.get(self.frame_path_key) or "").strip()
            if not frame_path:
                raise ValueError(f"Missing frame_path for sample_id={sample_id}.")
            if not Path(frame_path).is_file():
                raise FileNotFoundError(
                    f"VideoEspresso caption-group sample frame not found: {frame_path}"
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
                "Missing frame captions for VideoEspresso caption grouping. "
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
            raise ValueError("Missing frame captions for VideoEspresso caption grouping.")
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
                    "torch and transformers are required for BGE-M3 caption grouping."
                ) from exc

            self._validate_bge_m3_model_path()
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
            not path.is_file() for path in required_files
        ):
            raise FileNotFoundError(f"BGE-M3 caption embedding model files missing: {model_path}")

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

    def _caption_groups(self, deduped_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        groups = []
        caption_frame_index = 0
        for start in range(0, len(deduped_records), self.caption_group_size):
            caption_group_id = f"caption_group_{len(groups) + 1:06d}"
            frames = []
            for record in deduped_records[start : start + self.caption_group_size]:
                caption_frame_index += 1
                frames.append(
                    {
                        "caption_frame_id": f"caption_frame_{caption_frame_index:06d}",
                        "source_sample_id": record["source_sample_id"],
                        "segment_id": record["segment_id"],
                        "frame_index": record["frame_index"],
                        "timestamp_sec": record["timestamp_sec"],
                        "frame_path": record["frame_path"],
                        "caption": record["caption"],
                        "dedup_group_id": record["dedup_group_id"],
                    }
                )
            groups.append({"caption_group_id": caption_group_id, "frames": frames})
        return groups


__all__ = [
    "CAPTION_GROUP_COMPACT_SCHEMA_VERSION",
    "VideoEspressoCaptionGroupConstructionOperation",
]

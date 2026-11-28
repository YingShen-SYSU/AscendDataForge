from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any, Callable

from ....core.dataset import MultimodalDataset
from .base import BaseSyntheticRecipeExecutor


INATURALIST_IMAGE_QA_OPERATOR_TRACE = [
    "image_loading",
    "image_size_filter",
    "image_aspect_ratio_filter",
    "image_nsfw_filter",
    "image_captioning",
    "image_random_crop",
    "image_random_flip",
    "image_canny",
    "image_augmentation",
    "image_qae_materialization",
]

DEFAULT_ANNOTATION_QUESTIONS = {
    "scientific_name": "What is the scientific name of the species shown in the image?",
    "common_name": "What is a common English name for the species shown in the image?",
    "family": "Which family does the species shown in the image belong to?",
    "genus": "Which genus does the species shown in the image belong to?",
    "class": "Which class does the species shown in the image belong to?",
}

ANNOTATION_FACT_PATHS = {
    "scientific_name": (
        ("scientific_name",),
        ("taxonomy", "scientific_name"),
        ("taxon", "name"),
        ("category", "scientific_name"),
        ("category", "name"),
        ("category", "taxonomy", "scientific_name"),
        ("inaturalist", "scientific_name"),
        ("inaturalist", "taxonomy", "scientific_name"),
        ("inaturalist", "taxon", "name"),
        ("inaturalist", "category", "scientific_name"),
        ("inaturalist", "category", "name"),
        ("inaturalist", "category", "taxonomy", "scientific_name"),
    ),
    "common_name": (
        ("common_name",),
        ("preferred_common_name",),
        ("english_common_name",),
        ("category", "common_name"),
        ("category", "preferred_common_name"),
        ("category", "english_common_name"),
        ("inaturalist", "common_name"),
        ("inaturalist", "preferred_common_name"),
        ("inaturalist", "english_common_name"),
        ("inaturalist", "category", "common_name"),
        ("inaturalist", "category", "preferred_common_name"),
        ("inaturalist", "category", "english_common_name"),
    ),
    "family": (
        ("family",),
        ("taxonomy", "family"),
        ("taxon", "family"),
        ("category", "family"),
        ("category", "taxonomy", "family"),
        ("inaturalist", "family"),
        ("inaturalist", "taxonomy", "family"),
        ("inaturalist", "taxon", "family"),
        ("inaturalist", "category", "family"),
        ("inaturalist", "category", "taxonomy", "family"),
    ),
    "genus": (
        ("genus",),
        ("taxonomy", "genus"),
        ("taxon", "genus"),
        ("category", "genus"),
        ("category", "taxonomy", "genus"),
        ("inaturalist", "genus"),
        ("inaturalist", "taxonomy", "genus"),
        ("inaturalist", "taxon", "genus"),
        ("inaturalist", "category", "genus"),
        ("inaturalist", "category", "taxonomy", "genus"),
    ),
    "class": (
        ("class",),
        ("taxonomy", "class"),
        ("taxon", "class"),
        ("category", "class"),
        ("category", "taxonomy", "class"),
        ("inaturalist", "class"),
        ("inaturalist", "taxonomy", "class"),
        ("inaturalist", "taxon", "class"),
        ("inaturalist", "category", "class"),
        ("inaturalist", "category", "taxonomy", "class"),
    ),
}

COMMON_NAME_LANGUAGE_PATHS = (
    ("common_name_language",),
    ("common_name_lang",),
    ("category", "common_name_language"),
    ("category", "common_name_lang"),
    ("category", "preferred_common_name_language"),
    ("category", "preferred_common_name_lang"),
    ("inaturalist", "common_name_language"),
    ("inaturalist", "common_name_lang"),
    ("inaturalist", "category", "common_name_language"),
    ("inaturalist", "category", "common_name_lang"),
    ("inaturalist", "category", "preferred_common_name_language"),
    ("inaturalist", "category", "preferred_common_name_lang"),
)

ENGLISH_COMMON_NAME_MARKERS = {"en", "eng", "english"}
NAKED_NUMBER_RE = re.compile(r"^\d+(?:\.0+)?$")


class InaturalistImageQaRecipeExecutor(BaseSyntheticRecipeExecutor):
    """Build open-ended image QA units from iNaturalist annotation rows."""

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        config = self.section_config("inaturalist_image_qa")
        image_key = (
            config.get("image_key")
            or self.params.get("image_key")
            or self.params.get("input_key")
            or "image_path"
        )
        output_key = config.get("output_key") or self.params.get("output_key") or "inat_qa_units"
        summary_key = (
            config.get("summary_key") or self.params.get("summary_key") or "inat_qa_summary"
        )
        source_family = str(
            config.get("source_family")
            or self.params.get("source_family")
            or "inat_annotation"
        )
        curriculum_stage = int(
            config.get("curriculum_stage")
            or self.params.get("curriculum_stage")
            or 1
        )
        questioner = config.get("questioner") or self.params.get("questioner")
        if questioner is not None and not callable(questioner):
            raise ValueError("inaturalist_image_qa questioner must be callable.")

        def build_row(row):
            row = dict(row)
            try:
                teacher_payload = self._call_questioner(questioner, row)
                units, dropped_count = self._build_qa_units(
                    row=row,
                    teacher_payload=teacher_payload,
                    image_key=str(image_key),
                    source_family=source_family,
                    curriculum_stage=curriculum_stage,
                )
                row[output_key] = units
                row[summary_key] = self._build_summary(
                    units=units,
                    dropped_count=dropped_count,
                    source_family=source_family,
                    curriculum_stage=curriculum_stage,
                )
                self._attach_row_evidence_refs(row, output_key, units)
                return row
            except Exception as exc:
                if self.on_error == "mark_failed":
                    return self.mark_failed(row, exc)
                raise

        dataset = dataset.map(build_row)
        return self.annotate_dataset(
            dataset,
            output_keys=[output_key],
            modality=["image", "text"],
            generator_model=self.resolve_generator_model(config),
        )

    def _call_questioner(
        self,
        questioner: Callable[[dict[str, Any]], Any] | None,
        row: dict[str, Any],
    ) -> dict[str, Any]:
        if questioner is None:
            return {}
        payload = self.call_with_retries(questioner, row)
        if payload is None:
            return {}
        if isinstance(payload, dict):
            return dict(payload)
        if isinstance(payload, str):
            parsed = self._parse_json_object(payload)
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("inaturalist_image_qa questioner must return a dict or JSON object.")

    def _build_qa_units(
        self,
        row: dict[str, Any],
        teacher_payload: dict[str, Any],
        image_key: str,
        source_family: str,
        curriculum_stage: int,
    ) -> tuple[list[dict[str, Any]], int]:
        metadata = self._image_metadata(row, image_key)
        teacher_questions = self._mapping_payload(teacher_payload.get("questions"))
        teacher_answers = self._mapping_payload(teacher_payload.get("answers"))

        units: list[dict[str, Any]] = []
        dropped_count = 0
        for fact_key, question in DEFAULT_ANNOTATION_QUESTIONS.items():
            fact_value, source_field = self._first_path_value(
                row,
                ANNOTATION_FACT_PATHS[fact_key],
            )
            if not fact_value:
                continue
            if fact_key == "common_name" and self._has_non_english_common_name_marker(row):
                dropped_count += 1
                continue

            question_text = self._string_value(teacher_questions.get(fact_key)) or question
            if self._drops_hardiness_numeric_answer(
                question_text,
                fact_value,
                source_field,
            ):
                dropped_count += 1
                continue

            unit = self._qa_unit(
                question=question_text,
                answer=fact_value,
                answer_source=f"annotation.{fact_key}",
                image_metadata=metadata,
                source_family=source_family,
                curriculum_stage=curriculum_stage,
                fact_key=fact_key,
                question_family="annotation_fact",
                evidence_source=source_field,
                quality_flags=["source_answer"],
            )
            teacher_answer = self._string_value(teacher_answers.get(fact_key))
            if teacher_answer:
                unit["teacher_answer_copy_check"] = teacher_answer
            units.append(unit)

        visible_units, visible_drops = self._visible_qa_units(
            teacher_payload=teacher_payload,
            image_metadata=metadata,
            source_family=source_family,
            curriculum_stage=curriculum_stage,
        )
        units.extend(visible_units)
        dropped_count += visible_drops
        return units, dropped_count

    def _visible_qa_units(
        self,
        teacher_payload: dict[str, Any],
        image_metadata: dict[str, Any],
        source_family: str,
        curriculum_stage: int,
    ) -> tuple[list[dict[str, Any]], int]:
        raw_items: list[Any] = []
        for key in ("visible_qa", "visual_qa"):
            value = teacher_payload.get(key)
            if isinstance(value, list):
                raw_items.extend(value)

        units = []
        dropped_count = 0
        for item in raw_items:
            if not isinstance(item, dict):
                dropped_count += 1
                continue
            question = self._string_value(item.get("question"))
            answer = self._string_value(item.get("answer"))
            decision = self._string_value(item.get("decision")).lower()
            if (
                not question
                or not answer
                or decision in {"reject", "drop"}
                or self._is_high_uncertainty(item.get("uncertainty"))
                or self._drops_hardiness_numeric_answer(question, answer, item.get("evidence"))
            ):
                dropped_count += 1
                continue

            fact_key = self._string_value(item.get("fact_key")) or "visible_qa"
            quality_flags = ["teacher_visible_evidence"]
            if decision:
                quality_flags.append(f"decision:{decision}")
            unit = self._qa_unit(
                question=question,
                answer=answer,
                answer_source="teacher.visible_evidence",
                image_metadata=image_metadata,
                source_family=source_family,
                curriculum_stage=curriculum_stage,
                fact_key=fact_key,
                question_family="visible_qa",
                evidence_source=self._string_value(item.get("evidence")),
                quality_flags=quality_flags,
            )
            if item.get("uncertainty") is not None:
                unit["teacher_uncertainty"] = self._string_value(item.get("uncertainty"))
            units.append(unit)
        return units, dropped_count

    def _qa_unit(
        self,
        question: str,
        answer: str,
        answer_source: str,
        image_metadata: dict[str, Any],
        source_family: str,
        curriculum_stage: int,
        fact_key: str,
        question_family: str,
        evidence_source: str,
        quality_flags: list[str],
    ) -> dict[str, Any]:
        evidence_refs = {
            "source_family": source_family,
            "image_path": image_metadata["image_path"],
            "image_id": image_metadata["image_id"],
            "annotation_id": image_metadata["annotation_id"],
            "category_id": image_metadata["category_id"],
            "fact_key": fact_key,
        }
        if evidence_source:
            evidence_refs["source_field"] = evidence_source

        return {
            "question": question,
            "answer": answer,
            "answer_source": answer_source,
            "image_path": image_metadata["image_path"],
            "image_exists": image_metadata["image_exists"],
            "image_id": image_metadata["image_id"],
            "annotation_id": image_metadata["annotation_id"],
            "category_id": image_metadata["category_id"],
            "source_family": source_family,
            "curriculum_stage": curriculum_stage,
            "operator_trace": list(INATURALIST_IMAGE_QA_OPERATOR_TRACE),
            "operator_trace_status": "planned_required_chain",
            "evidence_refs": evidence_refs,
            "quality_flags": list(quality_flags),
            "fact_key": fact_key,
            "question_family": question_family,
        }

    def _attach_row_evidence_refs(
        self,
        row: dict[str, Any],
        output_key: str,
        units: list[dict[str, Any]],
    ) -> None:
        if not units:
            return
        refs = [
            {
                "fact_key": unit.get("fact_key"),
                "question_family": unit.get("question_family"),
                "answer_source": unit.get("answer_source"),
                "evidence_refs": dict(unit.get("evidence_refs") or {}),
            }
            for unit in units
        ]
        existing = row.get(self.evidence_refs_key)
        if isinstance(existing, dict):
            existing = dict(existing)
        else:
            existing = {}
        existing[output_key] = refs
        row[self.evidence_refs_key] = existing

    def _image_metadata(self, row: dict[str, Any], image_key: str) -> dict[str, Any]:
        image_path = self._image_path(row, image_key)
        image_exists = bool(image_path and os.path.exists(image_path))
        return {
            "image_path": image_path,
            "image_exists": image_exists,
            "image_id": self._first_metadata_value(
                row,
                (
                    ("image_id",),
                    ("image", "id"),
                    ("image", "image_id"),
                    ("inaturalist", "image_id"),
                    ("inaturalist", "image", "id"),
                    ("inaturalist", "image", "image_id"),
                ),
            ),
            "annotation_id": self._first_metadata_value(
                row,
                (
                    ("annotation_id",),
                    ("annotation", "id"),
                    ("annotation", "annotation_id"),
                    ("inaturalist", "annotation_id"),
                    ("inaturalist", "annotation", "id"),
                    ("inaturalist", "annotation", "annotation_id"),
                ),
            ),
            "category_id": self._first_metadata_value(
                row,
                (
                    ("category_id",),
                    ("annotation", "category_id"),
                    ("category", "id"),
                    ("category", "category_id"),
                    ("inaturalist", "category_id"),
                    ("inaturalist", "annotation", "category_id"),
                    ("inaturalist", "category", "id"),
                    ("inaturalist", "category", "category_id"),
                ),
            ),
        }

    def _image_path(self, row: dict[str, Any], image_key: str) -> str:
        paths = (
            (image_key, "path"),
            (image_key, "image_path"),
            (image_key, "file_name"),
            (image_key,),
            ("image_path",),
            ("image", "path"),
            ("image", "image_path"),
            ("image", "file_name"),
            ("inaturalist", "image_path"),
            ("inaturalist", "image", "path"),
            ("inaturalist", "image", "image_path"),
            ("inaturalist", "image", "file_name"),
            ("file_name",),
            ("url",),
        )
        return self._first_metadata_value(row, paths)

    def _build_summary(
        self,
        units: list[dict[str, Any]],
        dropped_count: int,
        source_family: str,
        curriculum_stage: int,
    ) -> dict[str, Any]:
        counts_by_source = Counter(unit["answer_source"] for unit in units)
        counts_by_family = Counter(unit["question_family"] for unit in units)
        return {
            "generated_count": len(units),
            "dropped_count": dropped_count,
            "counts_by_source": dict(counts_by_source),
            "counts_by_question_family": dict(counts_by_family),
            "source_family": source_family,
            "curriculum_stage": curriculum_stage,
        }

    def _has_non_english_common_name_marker(self, row: dict[str, Any]) -> bool:
        marker = self._first_metadata_value(row, COMMON_NAME_LANGUAGE_PATHS)
        return bool(marker and marker.lower() not in ENGLISH_COMMON_NAME_MARKERS)

    def _drops_hardiness_numeric_answer(
        self,
        question: Any,
        answer: Any,
        source: Any,
    ) -> bool:
        answer_text = self._string_value(answer)
        context = f"{self._string_value(question)} {self._string_value(source)}".lower()
        return "hardiness" in context and bool(NAKED_NUMBER_RE.match(answer_text))

    def _is_high_uncertainty(self, value: Any) -> bool:
        text = self._string_value(value).lower()
        if text == "high":
            return True
        try:
            return float(text) >= 0.75
        except (TypeError, ValueError):
            return False

    def _first_path_value(
        self,
        row: dict[str, Any],
        paths: tuple[tuple[str, ...], ...],
    ) -> tuple[str, str]:
        for path in paths:
            value = self._value_at_path(row, path)
            text = self._string_value(value)
            if text:
                return text, ".".join(path)
        return "", ""

    def _first_metadata_value(
        self,
        row: dict[str, Any],
        paths: tuple[tuple[str, ...], ...],
    ) -> str:
        value, _source_field = self._first_path_value(row, paths)
        return value

    @staticmethod
    def _mapping_payload(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}

    @staticmethod
    def _parse_json_object(value: str) -> dict[str, Any] | None:
        text = value.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _value_at_path(row: dict[str, Any], path: tuple[str, ...]) -> Any:
        current: Any = row
        for part in path:
            if not isinstance(current, dict) or part not in current:
                return None
            current = current[part]
        return current

    @staticmethod
    def _string_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value).strip()


__all__ = [
    "INATURALIST_IMAGE_QA_OPERATOR_TRACE",
    "InaturalistImageQaRecipeExecutor",
]

from __future__ import annotations

from typing import Any, Dict, Optional

from .augmentation_operator import AugmentationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType
from ...utils.qae_materialization import (
    materialize_qae_unit,
    materialize_qae_units,
)


class QaeMaterializationOperation(AugmentationOperation):
    operation_type = OperationType.AUGMENTATION
    PARAMS_SCHEMA = {
        "category": "augmentation",
        "description": "将通用 QA evidence units 物化为统一 QAE triplets",
        "params": {
            "qa_units_key": {
                "type": "string",
                "required": False,
                "default": "qa_units",
            },
            "output_key": {
                "type": "string",
                "required": False,
                "default": "qae_triplets",
            },
            "result_key": {
                "type": "string",
                "required": False,
                "default": "materialization_result",
            },
            "reasoning_units_key": {
                "type": "string",
                "required": False,
                "default": "reasoning_units",
            },
            "materialization_mode": {
                "type": "string",
                "required": False,
                "default": "DIRECT_BINDING",
            },
            "triplet_id_prefix": {
                "type": "string",
                "required": False,
                "default": "tri",
            },
            "preserve_triplet_ids": {
                "type": "boolean",
                "required": False,
                "default": True,
            },
            "source_items_key": {
                "type": "string",
                "required": False,
                "default": None,
            },
            "source_count_metric_key": {
                "type": "string",
                "required": False,
                "default": None,
            },
        },
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self.qa_units_key = self.params.get("qa_units_key", "qa_units")
        self.output_key = self.params.get("output_key", "qae_triplets")
        self.result_key = self.params.get("result_key", "materialization_result")
        self.reasoning_units_key = self.params.get(
            "reasoning_units_key",
            "reasoning_units",
        )
        self.materialization_mode = str(
            self.params.get("materialization_mode") or "DIRECT_BINDING"
        ).upper()
        self.triplet_id_prefix = str(self.params.get("triplet_id_prefix") or "tri")
        self.preserve_triplet_ids = bool(self.params.get("preserve_triplet_ids", True))
        self.source_items_key = self.params.get("source_items_key")
        self.source_count_metric_key = self.params.get("source_count_metric_key")

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        def materialize_row(row):
            row = dict(row)
            source_count = self._source_count(row)
            result = materialize_qae_units(
                row.get(self.qa_units_key) or [],
                materialization_mode=self.materialization_mode,
                triplet_id_prefix=self.triplet_id_prefix,
                preserve_triplet_ids=self.preserve_triplet_ids,
                source_count=source_count,
                source_count_metric_key=self.source_count_metric_key,
            )
            row[self.output_key] = result["qae_triplets"]
            row[self.result_key] = result
            row["materialization_mode"] = result["materialization_mode"]
            row["materialization_metrics"] = result["global_metrics"]
            if self.reasoning_units_key and result.get("reasoning_units"):
                row[self.reasoning_units_key] = result["reasoning_units"]
            return row

        return dataset.map(materialize_row)

    def _source_count(self, row: dict[str, Any]) -> int | None:
        if not self.source_items_key:
            return None
        value = row.get(self.source_items_key)
        if isinstance(value, (list, tuple, dict)):
            return len(value)
        if value is None:
            return 0
        return 1


QaeTripletMaterializationOperation = QaeMaterializationOperation


__all__ = [
    "QaeMaterializationOperation",
    "QaeTripletMaterializationOperation",
    "materialize_qae_unit",
    "materialize_qae_units",
]

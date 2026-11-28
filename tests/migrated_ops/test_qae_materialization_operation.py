"""Tests for the generic QAE materialization operation."""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault("torch", types.ModuleType("torch"))

from multimodal_data_processor.core.operation_registry import OperationRegistry
from multimodal_data_processor.tracking.tracking import OperationType


def test_qae_materialization_operation_is_exported_and_registered():
    from multimodal_data_processor.operations.augmentation import (
        QaeMaterializationOperation,
    )

    assert QaeMaterializationOperation.operation_type == OperationType.AUGMENTATION
    op = OperationRegistry.create_operation(
        "qae_materialization",
        {"materialization_mode": "KG_PATH_BINDING"},
    )
    assert isinstance(op, QaeMaterializationOperation)
    assert op.materialization_mode == "KG_PATH_BINDING"


def test_materialize_qae_units_preserves_reasoning_metadata():
    from multimodal_data_processor.operations.augmentation.qae_materialization_operation import (
        materialize_qae_units,
    )

    result = materialize_qae_units(
        [
            {
                "unit_id": "kg_unit_0001",
                "triplet_id": "krvqa_tri_000001",
                "question": "Which taxon name is linked to the image species?",
                "answer": "Ameiurus nebulosus",
                "choices": [
                    "Ameiurus nebulosus",
                    "Ptilotula penicillata",
                    "Ranunculus californicus",
                    "Corvus albus",
                ],
                "correct": [True, False, False, False],
                "triplet_type": "single_hop",
                "question_type": "knowledge_reasoning_vqa",
                "evidence_refs": {
                    "image": {"image_id": "100", "image_path": "100.jpg"},
                    "kg": {"entity_id": "Q1", "property_route": ["P225"]},
                },
                "reasoning_units": [
                    {
                        "reasoning_unit_id": "reason_0001",
                        "program_answer": "Ameiurus nebulosus",
                    }
                ],
            }
        ],
        materialization_mode="KG_PATH_BINDING",
        source_count=7,
        source_count_metric_key="source_qa_units",
    )

    assert result["materialization_mode"] == "KG_PATH_BINDING"
    assert result["global_metrics"] == {
        "total_qa_units": 1,
        "total_triplets": 1,
        "llm_materialized_triplets": 0,
        "source_qa_units": 7,
    }
    assert result["qae_triplets"] == [
        {
            "id": "krvqa_tri_000001",
            "triplet_id": "krvqa_tri_000001",
            "source_unit_id": "kg_unit_0001",
            "question": "Which taxon name is linked to the image species?",
            "answer": "Ameiurus nebulosus",
            "choices": [
                "Ameiurus nebulosus",
                "Ptilotula penicillata",
                "Ranunculus californicus",
                "Corvus albus",
            ],
            "correct": [True, False, False, False],
            "triplet_type": "single_hop",
            "question_type": "knowledge_reasoning_vqa",
            "evidence_refs": {
                "image": {"image_id": "100", "image_path": "100.jpg"},
                "kg": {"entity_id": "Q1", "property_route": ["P225"]},
            },
            "materialization_mode": "KG_PATH_BINDING",
        }
    ]
    assert result["reasoning_units"] == [
        {
            "reasoning_unit_id": "reason_0001",
            "program_answer": "Ameiurus nebulosus",
        }
    ]

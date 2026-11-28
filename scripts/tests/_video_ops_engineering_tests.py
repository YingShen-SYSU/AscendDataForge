"""
scripts/tests 下工程化视频算子的本地 pytest 测试集合。
这些测试不再依赖根目录 tests/migrated_ops。
"""
import json
import os
import sys

import pytest


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import ray
    HAS_RAY = True
except ImportError:
    ray = None
    HAS_RAY = False

pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")

if HAS_RAY:
    from multimodal_data_processor.core.dataset import MultimodalDataset
    from multimodal_data_processor.core.operation import Operation
    from multimodal_data_processor.core.operation_registry import OperationRegistry
    from multimodal_data_processor.operations.augmentation.video_scaffold_construction_operation import (
        build_action_graph_scaffold,
        build_event_tree_scaffold,
        build_narration_chunk_scaffolds,
    )
    from multimodal_data_processor.tracking.tracking import OperationType
    from multimodal_data_processor.utils.video_ops_utils import (
        attach_context_windows,
        build_filter_hints,
        build_qae_materialization_evidence_map,
        build_quality_records,
        build_revision_records,
        build_temporal_description_map,
        build_temporal_sample_map,
        build_temporal_text_map,
        load_text_entries,
        materialize_qae_from_scaffold,
        merge_stitch_segments,
        merge_text_signals_by_segment,
        resolve_frame_count,
        sec_to_frame,
        unique_preserve_order,
    )


def fake_action_scene_classifier(samples, frame_path_key):
    label_map = {
        "frame_open.jpg": "opening",
        "frame_take.jpg": "taking",
        "frame_stir.jpg": "stirring",
        "frame_dance_a.jpg": "dancing",
        "frame_dance_b.jpg": "dancing",
        "frame_run.jpg": "running",
    }
    return [
        {
            "label": label_map[sample[frame_path_key]],
            "score": 0.9,
            "segment_id": str(sample["segment_id"]),
            "sample_id": str(sample["sample_id"]),
            "frame_path": sample[frame_path_key],
            "frame_index": sample.get("frame_index"),
            "timestamp_sec": sample.get("timestamp_sec"),
        }
        for sample in samples
    ]


class TestVideoResizeAspectRatioOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation

        assert VideoResizeAspectRatioOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation

        op = VideoResizeAspectRatioOperation({})
        assert op.params.get("video_key") == "video_path"
        assert op.params.get("output_key") == "output_video_path"
        assert op.params.get("output_folder") == "./output/videos/"
        assert op.params.get("target_aspect_ratio_range") == [1.7, 1.9]

    def test_custom_params(self):
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation

        op = VideoResizeAspectRatioOperation(
            {
                "video_key": "my_video",
                "output_key": "resized_video",
                "output_folder": "./custom/output/",
                "target_aspect_ratio_range": [1.6, 1.8],
            }
        )
        assert op.params.get("video_key") == "my_video"
        assert op.params.get("output_key") == "resized_video"
        assert op.params.get("output_folder") == "./custom/output/"
        assert op.params.get("target_aspect_ratio_range") == [1.6, 1.8]


class TestVideoPartitionOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoPartitionOperation

        assert VideoPartitionOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoPartitionOperation

        op = VideoPartitionOperation({})
        assert op.params.get("video_key") == "video_path"
        assert op.params.get("partition_mode") == "FIXED"
        assert op.params.get("chunk_duration_sec") == 5.0
        assert op.params.get("shot_fps") == 1.0

    def test_execute_fixed_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoPartitionOperation

        ds = ray.data.from_items([{"video_path": "demo.mp4", "video_duration_sec": 12.0}])
        dataset = MultimodalDataset(dataset=ds)
        op = VideoPartitionOperation({"chunk_duration_sec": 5.0, "shot_fps": 2.0})

        row = op.execute(dataset).dataset.take(1)[0]
        assert len(row["segments"]) == 3
        assert row["segments"][0]["timestamp_range"] == {"start_sec": 0.0, "end_sec": 5.0}
        assert row["partition_metrics"]["total_segments"] == 3

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation("video_partition", {"video_duration_sec": 6.0})
        assert op is not None
        assert isinstance(op, Operation)

    def test_partition_shot_mode_uses_row_level_shot_fps(self):
        from multimodal_data_processor.operations.augmentation import VideoPartitionOperation

        op = VideoPartitionOperation(
            {
                "partition_mode": "SHOT",
                "shot_threshold": 0.5,
                "shot_fps": 1.0,
                "min_segment_duration_sec": 0.0,
            }
        )
        result = op.partition(
            video_path="demo.mp4",
            shot_scores=[0.0, 0.9, 0.0, 0.0],
            shot_fps=2.0,
        )

        assert result["partition_details"]["fps"] == pytest.approx(2.0)
        assert result["segments"][0]["frame_range"]["end_frame"] == 1


class TestVideoPartitionUtils:
    def test_sec_to_frame(self):
        assert sec_to_frame(2.5, 4) == 10


class TestVideoContextOrchestrationOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.filtering import VideoContextOrchestrationOperation

        assert VideoContextOrchestrationOperation.operation_type == OperationType.FILTERING

    def test_default_params(self):
        from multimodal_data_processor.operations.filtering import VideoContextOrchestrationOperation

        op = VideoContextOrchestrationOperation({})
        assert op.params.get("segments_key") == "segments"
        assert op.params.get("output_key") == "segments"
        assert op.params.get("orchestration_mode") == "MERGE_STITCH"
        assert op.params.get("merge_gap_sec") == 0.5

    def test_execute_merge_stitch_mode(self):
        from multimodal_data_processor.operations.filtering import VideoContextOrchestrationOperation

        ds = ray.data.from_items(
            [
                {
                    "segments": [
                        {
                            "segment_id": "seg_0001",
                            "text": "hello",
                            "duration_sec": 0.6,
                            "timestamp_range": {"start_sec": 0.0, "end_sec": 0.6},
                        },
                        {
                            "segment_id": "seg_0002",
                            "text": "world",
                            "duration_sec": 0.7,
                            "timestamp_range": {"start_sec": 0.8, "end_sec": 1.5},
                        },
                    ]
                }
            ]
        )
        dataset = MultimodalDataset(dataset=ds)
        op = VideoContextOrchestrationOperation(
            {
                "orchestration_mode": "MERGE_STITCH",
                "merge_gap_sec": 0.3,
                "max_merge_span_sec": 5.0,
                "min_valid_duration_sec": 1.0,
            }
        )

        row = op.execute(dataset).dataset.take(1)[0]
        assert row["orchestration_mode"] == "MERGE_STITCH"
        assert row["segments"][0]["stitch_group_id"] == "stitch_0001"
        assert row["segments"][1]["stitch_group_id"] == "stitch_0001"

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation(
            "video_context_orchestration",
            {"orchestration_mode": "FILTER_HINT"},
        )
        assert op is not None
        assert isinstance(op, Operation)


class TestVideoContextOrchestrationUtils:
    def test_attach_context_windows(self):
        segments = attach_context_windows(
            segments=[
                {
                    "segment_id": "seg_0001",
                    "text": "a",
                    "duration_sec": 1.0,
                    "timestamp_range": {"start_sec": 0.0, "end_sec": 1.0},
                },
                {
                    "segment_id": "seg_0002",
                    "text": "b",
                    "duration_sec": 1.0,
                    "timestamp_range": {"start_sec": 1.5, "end_sec": 2.5},
                },
            ],
            context_window_sec=1.0,
            max_context_segments=4,
        )
        assert segments[0]["context_window_refs"] == ["seg_0002"]
        assert segments[1]["context_window_refs"] == ["seg_0001"]

    def test_build_filter_hints(self):
        segments = build_filter_hints(
            segments=[
                {
                    "segment_id": "seg_0001",
                    "text": "",
                    "duration_sec": 0.5,
                    "timestamp_range": {"start_sec": 0.0, "end_sec": 0.5},
                },
                {
                    "segment_id": "seg_0002",
                    "text": "Hello",
                    "duration_sec": 1.2,
                    "timestamp_range": {"start_sec": 0.6, "end_sec": 1.8},
                },
                {
                    "segment_id": "seg_0003",
                    "text": "hello",
                    "duration_sec": 1.1,
                    "timestamp_range": {"start_sec": 2.0, "end_sec": 3.1},
                },
            ],
            min_valid_duration_sec=1.0,
            merge_gap_sec=0.5,
        )
        assert "blank_text" in segments[0]["cleanup_flags"]
        assert "near_duplicate" in segments[2]["cleanup_flags"]

    def test_merge_stitch_segments(self):
        segments = merge_stitch_segments(
            segments=[
                {
                    "segment_id": "seg_0001",
                    "text": "a",
                    "duration_sec": 0.5,
                    "timestamp_range": {"start_sec": 0.0, "end_sec": 0.5},
                },
                {
                    "segment_id": "seg_0002",
                    "text": "b",
                    "duration_sec": 0.5,
                    "timestamp_range": {"start_sec": 0.7, "end_sec": 1.2},
                },
            ],
            merge_gap_sec=0.3,
            max_merge_span_sec=5.0,
            min_valid_duration_sec=1.0,
        )
        assert segments[0]["stitch_group_id"] == "stitch_0001"
        assert segments[1]["stitch_group_id"] == "stitch_0001"


class TestVideoSamplingOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoSamplingOperation

        assert VideoSamplingOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoSamplingOperation

        op = VideoSamplingOperation({})
        assert op.params.get("video_key") == "video_path"
        assert op.params.get("segments_key") == "segments"
        assert op.params.get("sampling_mode") == "CENTER"
        assert op.params.get("num_frames") == 4

    def test_execute_center_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoSamplingOperation

        ds = ray.data.from_items(
            [
                {
                    "video_path": "demo.mp4",
                    "segments": [
                        {
                            "segment_id": "seg_0001",
                            "timestamp_range": {"start_sec": 0.0, "end_sec": 2.0},
                            "frame_range": {"start_frame": 0, "end_frame": 4},
                        }
                    ],
                    "video_fps": 2.0,
                }
            ]
        )
        dataset = MultimodalDataset(dataset=ds)
        op = VideoSamplingOperation({"sampling_mode": "CENTER"})

        row = op.execute(dataset).dataset.take(1)[0]
        assert len(row["samples"]) == 1
        assert row["samples"][0]["frame_index"] == 1
        assert row["samples"][0]["timestamp_sec"] == pytest.approx(0.5)

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation("video_sampling", {"sampling_mode": "CENTER"})
        assert op is not None
        assert isinstance(op, Operation)

    def test_sample_frame_path_generation(self, tmp_path):
        from multimodal_data_processor.operations.augmentation import VideoSamplingOperation

        op = VideoSamplingOperation({"frame_output_dir": str(tmp_path), "frame_image_format": ".jpg"})
        sample = {"sample_id": "smp_000001", "frame_index": 7}
        output_path = op._sample_frame_path("/videos/demo.mp4", sample)

        assert output_path.endswith(os.path.join("smp_000001_7.jpg"))
        assert str(tmp_path) in output_path


class TestVideoSamplingUtils:
    def test_unique_preserve_order(self):
        assert unique_preserve_order([1, 2, 2, 3, 1]) == [1, 2, 3]

    def test_resolve_frame_count(self):
        assert resolve_frame_count({"start_frame": 10, "end_frame": 13}) == 3


class TestVideoMultigranularityDescriptionOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoMultigranularityDescriptionOperation

        assert VideoMultigranularityDescriptionOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoMultigranularityDescriptionOperation

        op = VideoMultigranularityDescriptionOperation({})
        assert op.params.get("segments_key") == "segments"
        assert op.params.get("samples_key") == "samples"
        assert op.params.get("description_mode") == "SEGMENT_DESCRIPTION"
        assert op.params.get("frame_path_key") == "frame_path"

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation(
            "video_multigranularity_description",
            {"description_mode": "SEGMENT_DESCRIPTION"},
        )
        assert op is not None
        assert isinstance(op, Operation)

    def test_describe_segments_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoMultigranularityDescriptionOperation

        op = VideoMultigranularityDescriptionOperation({"description_mode": "SEGMENT_DESCRIPTION"})
        op._load_caption_components = lambda: (object(), object(), object())
        op._caption_frame = lambda frame_path, prompt_text, model, processor, torch, caption_cache: {
            "frame_a.jpg": "cat on sofa",
            "frame_b.jpg": "cat on sofa",
            "frame_c.jpg": "dog running",
        }[frame_path]

        result = op.describe(
            segments=[{"segment_id": "seg_0001"}, {"segment_id": "seg_0002"}],
            samples=[
                {"sample_id": "smp_000001", "segment_id": "seg_0001", "frame_path": "frame_a.jpg"},
                {"sample_id": "smp_000002", "segment_id": "seg_0001", "frame_path": "frame_b.jpg"},
                {"sample_id": "smp_000003", "segment_id": "seg_0002", "frame_path": "frame_c.jpg"},
            ],
        )

        assert result["description_mode"] == "SEGMENT_DESCRIPTION"
        assert result["global_metrics"]["total_description_units"] == 2
        assert result["description_units"][0]["description_text"] == "cat on sofa"
        assert result["description_units"][1]["description_text"] == "dog running"


class TestVideoTemporalStructureOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoTemporalStructureOperation

        assert VideoTemporalStructureOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoTemporalStructureOperation

        op = VideoTemporalStructureOperation({})
        assert op.params.get("segments_key") == "segments"
        assert op.params.get("samples_key") == "samples"
        assert op.params.get("temporal_mode") == "EVENT_WINDOW"
        assert op.params.get("chain_window_size") == 3

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation(
            "video_temporal_structure",
            {"temporal_mode": "EVENT_WINDOW"},
        )
        assert op is not None
        assert isinstance(op, Operation)

    def test_extract_event_window_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoTemporalStructureOperation

        op = VideoTemporalStructureOperation({"temporal_mode": "EVENT_WINDOW", "max_temporal_units": 2})
        result = op.extract(
            segments=[
                {"segment_id": "seg_0001", "timestamp_range": {"start_sec": 0.0, "end_sec": 1.0}},
                {"segment_id": "seg_0002", "timestamp_range": {"start_sec": 1.0, "end_sec": 2.0}},
            ],
            samples=[
                {"sample_id": "smp_000001", "segment_id": "seg_0001", "frame_path": "frame_a.jpg"},
                {"sample_id": "smp_000002", "segment_id": "seg_0002", "frame_path": "frame_b.jpg"},
            ],
            description_units=[
                {"segment_id": "seg_0001", "description_text": "person opens the door"},
                {"segment_id": "seg_0002", "description_text": "person enters the room"},
            ],
            text_signals=[{"segment_id": "seg_0001", "text": "door opens"}],
        )

        assert result["temporal_mode"] == "EVENT_WINDOW"
        assert result["global_metrics"]["total_temporal_structures"] == 2
        assert result["temporal_structures"][0]["temporal_unit_id"] == "tmp_000001"

    def test_execute_event_window_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoTemporalStructureOperation

        ds = ray.data.from_items(
            [
                {
                    "segments": [
                        {"segment_id": "seg_0001", "timestamp_range": {"start_sec": 0.0, "end_sec": 1.0}},
                        {"segment_id": "seg_0002", "timestamp_range": {"start_sec": 1.0, "end_sec": 2.0}},
                    ],
                    "samples": [
                        {"sample_id": "smp_000001", "segment_id": "seg_0001", "frame_path": "frame_a.jpg"},
                        {"sample_id": "smp_000002", "segment_id": "seg_0002", "frame_path": "frame_b.jpg"},
                    ],
                    "description_units": [
                        {"segment_id": "seg_0001", "description_text": "person opens the door"},
                        {"segment_id": "seg_0002", "description_text": "person enters the room"},
                    ],
                    "text_signals": [{"segment_id": "seg_0001", "text": "door opens"}],
                }
            ]
        )
        dataset = MultimodalDataset(dataset=ds)
        op = VideoTemporalStructureOperation({"temporal_mode": "EVENT_WINDOW"})

        row = op.execute(dataset).dataset.take(1)[0]
        assert row["temporal_mode"] == "EVENT_WINDOW"
        assert row["temporal_metrics"]["total_segments"] == 2
        assert len(row["temporal_structures"]) == 2


class TestVideoTemporalStructureUtils:
    def test_build_temporal_description_map(self):
        result = build_temporal_description_map(
            [
                {"segment_id": "seg_0001", "description_text": "first"},
                {"segment_id": "seg_0001", "description_text": "second"},
            ]
        )
        assert result == {"seg_0001": ["first", "second"]}

    def test_build_temporal_text_map(self):
        result = build_temporal_text_map(
            [
                {"segment_id": "seg_0001", "text": "subtitle"},
                {"segment_id": "seg_0001", "content": "ocr"},
            ]
        )
        assert result == {"seg_0001": ["subtitle", "ocr"]}


class TestVideoTextEvidenceOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoTextEvidenceOperation

        assert VideoTextEvidenceOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoTextEvidenceOperation

        op = VideoTextEvidenceOperation({})
        assert op.params.get("segments_key") == "segments"
        assert op.params.get("samples_key") == "samples"
        assert op.params.get("text_evidence_mode") == "OCR"
        assert op.params.get("merge_strategy") == "BY_SEGMENT"

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation(
            "video_text_evidence",
            {"text_evidence_mode": "OCR", "use_huggingface_ocr": False},
        )
        assert op is not None
        assert isinstance(op, Operation)

    def test_extract_ocr_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoTextEvidenceOperation

        op = VideoTextEvidenceOperation({"text_evidence_mode": "OCR", "use_huggingface_ocr": False})
        result = op.extract(
            segments=[{"segment_id": "seg_0001", "timestamp_range": {"start_sec": 0.0, "end_sec": 1.0}}],
            samples=[
                {
                    "sample_id": "smp_000001",
                    "segment_id": "seg_0001",
                    "timestamp_sec": 0.4,
                    "ocr_text": "欢迎光临",
                    "language": "zh",
                },
                {
                    "sample_id": "smp_000002",
                    "segment_id": "seg_0001",
                    "timestamp_sec": 0.7,
                    "ocr_text": "欢迎光临",
                    "language": "zh",
                },
            ],
        )

        assert result["text_evidence_mode"] == "OCR"
        assert result["global_metrics"]["total_text_signals"] == 1
        assert result["text_signals"][0]["text"] == "欢迎光临"

    def test_extract_subtitle_parse_mode(self, tmp_path):
        from multimodal_data_processor.operations.augmentation import VideoTextEvidenceOperation

        subtitle_path = tmp_path / "subtitle.json"
        subtitle_path.write_text(
            json.dumps(
                [
                    {"start_sec": 0.0, "end_sec": 0.8, "text": "第一句", "language": "zh"},
                    {"start_sec": 0.7, "end_sec": 1.4, "text": "第二句", "language": "zh"},
                ]
            ),
            encoding="utf-8",
        )

        op = VideoTextEvidenceOperation(
            {
                "text_evidence_mode": "SUBTITLE_PARSE",
                "merge_strategy": "BY_SEGMENT",
                "use_huggingface_ocr": False,
            }
        )
        result = op.extract(
            segments=[
                {"segment_id": "seg_0001", "timestamp_range": {"start_sec": 0.0, "end_sec": 1.0}},
                {"segment_id": "seg_0002", "timestamp_range": {"start_sec": 1.0, "end_sec": 2.0}},
            ],
            samples=[],
            video={"subtitle_uri": str(subtitle_path)},
        )

        assert result["global_metrics"]["total_text_signals"] == 2
        assert result["text_signals"][0]["text"] == "第一句 第二句"
        assert result["text_signals"][1]["text"] == "第二句"


class TestVideoTextEvidenceUtils:
    def test_load_text_entries_json_dict(self, tmp_path):
        text_path = tmp_path / "entries.json"
        text_path.write_text(json.dumps({"entries": [{"start_sec": 0.0, "text": "hello"}]}), encoding="utf-8")
        assert load_text_entries(str(text_path)) == [{"start_sec": 0.0, "text": "hello"}]

    def test_merge_text_signals_by_segment(self):
        result = merge_text_signals_by_segment(
            [
                {
                    "segment_id": "seg_0001",
                    "timestamp_range": {"start_sec": 0.2, "end_sec": 0.4},
                    "text_type": "OCR",
                    "text": "HELLO",
                    "language": "en",
                },
                {
                    "segment_id": "seg_0001",
                    "timestamp_range": {"start_sec": 0.5, "end_sec": 0.6},
                    "text_type": "OCR",
                    "text": "WORLD",
                    "language": "en",
                },
            ]
        )
        assert len(result) == 1
        assert result[0]["text"] == "HELLO WORLD"


class TestVideoScaffoldConstructionOperation:
    def _build_inputs(self):
        return {
            "description_units": [
                {"description_id": "desc_000001", "segment_id": "seg_0001", "description_text": "person opens drawer"},
                {"description_id": "desc_000002", "segment_id": "seg_0002", "description_text": "person takes spoon"},
                {"description_id": "desc_000003", "segment_id": "seg_0003", "description_text": "person stirs cup"},
            ],
            "temporal_structures": [
                {
                    "temporal_unit_id": "tmp_000001",
                    "segment_id": "seg_0001",
                    "segment_ids": ["seg_0001", "seg_0002", "seg_0003"],
                    "timestamp_range": {"start_sec": 0.0, "end_sec": 30.0},
                    "summary": "open drawer, take spoon, and stir cup",
                    "precedence_refs": ["seg_0001"],
                }
            ],
            "text_signals": [
                {"text_signal_id": "txt_000001", "segment_id": "seg_0001", "text": "drawer"},
                {"text_signal_id": "txt_000002", "segment_id": "seg_0002", "text": "spoon"},
                {"text_signal_id": "txt_000003", "segment_id": "seg_0003", "text": "cup"},
            ],
            "samples": [
                {"sample_id": "smp_000001", "segment_id": "seg_0001", "frame_path": "frame_open.jpg", "frame_index": 10},
                {"sample_id": "smp_000002", "segment_id": "seg_0002", "frame_path": "frame_take.jpg", "frame_index": 20},
                {"sample_id": "smp_000003", "segment_id": "seg_0003", "frame_path": "frame_stir.jpg", "frame_index": 30},
            ],
        }

    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoScaffoldConstructionOperation

        assert VideoScaffoldConstructionOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoScaffoldConstructionOperation

        op = VideoScaffoldConstructionOperation({})
        assert op.params.get("description_units_key") == "description_units"
        assert op.params.get("temporal_structures_key") == "temporal_structures"
        assert op.params.get("text_signals_key") == "text_signals"
        assert op.params.get("samples_key") == "samples"
        assert op.params.get("frame_path_key") == "frame_path"
        assert op.params.get("scaffold_mode") == "NARRATION_CHUNK"

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation("video_scaffold_construction", {"scaffold_mode": "EVENT_TREE"})
        assert op is not None
        assert isinstance(op, Operation)

    @pytest.mark.parametrize("mode", ["NARRATION_CHUNK", "EVENT_TREE", "ACTION_GRAPH"])
    def test_construct_modes(self, mode):
        from multimodal_data_processor.operations.augmentation import VideoScaffoldConstructionOperation

        op = VideoScaffoldConstructionOperation({"scaffold_mode": mode, "leaf_window_sec": 10.0})
        if mode == "ACTION_GRAPH":
            op._classify_action_scene_frames = fake_action_scene_classifier
        result = op.construct(**self._build_inputs())

        assert result["scaffold_mode"] == mode
        assert result["global_metrics"]["total_scaffold_units"] > 0
        assert all("scaffold_id" in unit for unit in result["scaffold_units"])

    def test_execute(self):
        from multimodal_data_processor.operations.augmentation import VideoScaffoldConstructionOperation

        dataset = MultimodalDataset(dataset=ray.data.from_items([self._build_inputs()]))
        op = VideoScaffoldConstructionOperation({"scaffold_mode": "EVENT_TREE", "leaf_window_sec": 10.0})

        row = op.execute(dataset).dataset.take(1)[0]
        assert row["scaffold_mode"] == "EVENT_TREE"
        assert row["scaffold_metrics"]["total_temporal_structures"] == 1
        assert len(row["scaffold_units"]) == 1


class TestVideoScaffoldConstructionUtils:
    def test_build_narration_chunk_scaffolds(self):
        result = build_narration_chunk_scaffolds(
            temporal_structures=[{"temporal_unit_id": "tmp_000001", "segment_id": "seg_0001"}],
            description_map={"seg_0001": {"ids": ["desc_000001"], "units": []}},
            text_map={
                "seg_0001": [
                    {"text_signal_id": "txt_000001", "segment_id": "seg_0001", "text": "drawer"},
                    {"text_signal_id": "txt_000002", "segment_id": "seg_0001", "text": "opens"},
                ]
            },
            scaffold_role="generation",
            max_children_per_unit=4,
        )
        assert result[0]["unit_type"] == "narration_chunk"
        assert result[0]["scaffold_summary"] == "drawer / opens"

    def test_build_action_graph_scaffold(self):
        result = build_action_graph_scaffold(
            temporal_structure={
                "temporal_unit_id": "tmp_000001",
                "segment_ids": ["seg_0001", "seg_0002"],
                "summary": "open drawer then take spoon",
            },
            description_map={
                "seg_0001": {"ids": ["desc_000001"], "units": [{"description_id": "desc_000001", "description_text": "opens drawer"}]},
                "seg_0002": {"ids": ["desc_000002"], "units": [{"description_id": "desc_000002", "description_text": "takes spoon"}]},
            },
            text_map={},
            sample_map=build_temporal_sample_map(
                [
                    {"sample_id": "smp_000001", "segment_id": "seg_0001", "frame_path": "frame_dance_a.jpg"},
                    {"sample_id": "smp_000002", "segment_id": "seg_0001", "frame_path": "frame_dance_b.jpg"},
                    {"sample_id": "smp_000003", "segment_id": "seg_0002", "frame_path": "frame_run.jpg"},
                ]
            ),
            scaffold_role="generation",
            max_children_per_unit=4,
            action_scene_classifier=fake_action_scene_classifier,
        )
        action_nodes = [node for node in result["action_nodes"] if node["node_type"] == "action"]
        assert [node["label"] for node in action_nodes] == ["dancing", "running"]


class TestVideoQaeMaterializationOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoQaeMaterializationOperation

        assert VideoQaeMaterializationOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoQaeMaterializationOperation

        op = VideoQaeMaterializationOperation({"use_llm_client": False})
        assert op.params.get("scaffold_units_key") == "scaffold_units"
        assert op.params.get("qa_drafts_key") == "qa_drafts"
        assert op.params.get("materialization_mode") == "JOINT_SYNTHESIS"
        assert op.params.get("triplet_type") == "single_hop"

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation(
            "video_qae_materialization",
            {"materialization_mode": "JOINT_SYNTHESIS", "use_llm_client": False},
        )
        assert op is not None
        assert isinstance(op, Operation)

    def test_execute_joint_synthesis_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoQaeMaterializationOperation

        ds = ray.data.from_items(
            [
                {
                    "scaffold_units": [
                        {
                            "scaffold_id": "scf_0001",
                            "scaffold_summary": "A person opens the door.",
                            "question_focus": "the door opening",
                            "question_type": "what",
                            "source_qa_draft_ids": ["draft_0001"],
                            "source_evidence_unit_ids": ["ev_0001"],
                        }
                    ],
                    "qa_drafts": [
                        {
                            "qa_draft_id": "draft_0001",
                            "question": "What happens at the start?",
                            "answer": "A person opens the door.",
                        }
                    ],
                    "evidence_units": [{"evidence_unit_id": "ev_0001", "evidence_summary": "The person opens the door."}],
                }
            ]
        )
        dataset = MultimodalDataset(dataset=ds)
        op = VideoQaeMaterializationOperation(
            {"use_llm_client": False, "materialization_mode": "JOINT_SYNTHESIS", "triplet_type": "single_hop"}
        )

        row = op.execute(dataset).dataset.take(1)[0]
        assert row["materialization_mode"] == "JOINT_SYNTHESIS"
        assert row["materialization_metrics"]["total_triplets"] == 1
        assert row["qae_triplets"][0]["triplet_id"] == "tri_000001"


class TestVideoQaeMaterializationUtils:
    def test_build_qae_materialization_evidence_map(self):
        evidence_map = build_qae_materialization_evidence_map(
            [
                {"evidence_unit_id": "ev_0001", "evidence_summary": "first"},
                {"evidence_unit_id": "ev_0002", "evidence_summary": "second"},
            ]
        )
        assert evidence_map["ev_0001"]["evidence_summary"] == "first"
        assert evidence_map["ev_0002"]["evidence_summary"] == "second"

    def test_materialize_qae_from_scaffold(self):
        qae_triplets = materialize_qae_from_scaffold(
            materialization_mode="DRAFT_BINDING",
            scaffold_units=[
                {
                    "scaffold_id": "scf_0001",
                    "scaffold_summary": "A dog runs across the yard.",
                    "question_focus": "the dog's movement",
                    "question_type": "what",
                    "source_qa_draft_ids": ["draft_0001"],
                    "source_evidence_unit_ids": ["ev_0001"],
                }
            ],
            qa_drafts=[{"qa_draft_id": "draft_0001", "question": "What is the dog doing?", "answer": "It runs across the yard."}],
            evidence_map={"ev_0001": {"evidence_unit_id": "ev_0001"}},
            triplet_type="multihop",
        )
        assert qae_triplets[0]["source_qa_draft_id"] == "draft_0001"
        assert qae_triplets[0]["triplet_type"] == "multihop"


class TestVideoConsistencyRevisionOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.augmentation import VideoConsistencyRevisionOperation

        assert VideoConsistencyRevisionOperation.operation_type == OperationType.AUGMENTATION

    def test_default_params(self):
        from multimodal_data_processor.operations.augmentation import VideoConsistencyRevisionOperation

        op = VideoConsistencyRevisionOperation({})
        assert op.params.get("qae_triplets_key") == "qae_triplets"
        assert op.params.get("scaffold_units_key") == "scaffold_units"
        assert op.params.get("revision_mode") == "FIELD_ALIGN"
        assert op.params.get("max_revision_rounds") == 1

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation("video_consistency_revision", {"revision_mode": "FIELD_ALIGN"})
        assert op is not None
        assert isinstance(op, Operation)

    def test_execute_field_align_mode(self):
        from multimodal_data_processor.operations.augmentation import VideoConsistencyRevisionOperation

        ds = ray.data.from_items(
            [
                {
                    "qae_triplets": [
                        {
                            "triplet_id": "tri_000001",
                            "scaffold_id": "scf_0001",
                            "question": "What happens?",
                            "answer": "What happens?",
                            "evidence_refs": {
                                "text": {"description_ids": [], "text_signal_ids": [], "evidence_unit_ids": ["ev_0001"]},
                                "image": {"frame_refs": [], "sample_ids": [], "frame_paths": []},
                                "temporal": {"temporal_unit_ids": []},
                            },
                        }
                    ],
                    "scaffold_units": [{"scaffold_id": "scf_0001", "scaffold_summary": "A person waves to the camera."}],
                    "qa_drafts": [],
                }
            ]
        )
        dataset = MultimodalDataset(dataset=ds)
        op = VideoConsistencyRevisionOperation({"revision_mode": "FIELD_ALIGN", "max_revision_rounds": 1})

        row = op.execute(dataset).dataset.take(1)[0]
        assert row["revision_mode"] == "FIELD_ALIGN"
        assert row["revision_metrics"]["total_revisions"] == 1
        assert row["revisions"][0]["after_fields"]["answer"] == "A person waves to the camera."


class TestVideoConsistencyRevisionUtils:
    def test_build_revision_records_evidence_patch(self):
        revisions = build_revision_records(
            revision_mode="EVIDENCE_PATCH",
            qae_triplets=[
                {
                    "triplet_id": "tri_000001",
                    "scaffold_id": "scf_0001",
                    "evidence_refs": {
                        "text": {"description_ids": [], "text_signal_ids": [], "evidence_unit_ids": []},
                        "image": {"frame_refs": [], "sample_ids": [], "frame_paths": []},
                        "temporal": {"temporal_unit_ids": []},
                    },
                }
            ],
            scaffold_units=[
                {
                    "scaffold_id": "scf_0001",
                    "source_evidence_unit_ids": ["ev_0001"],
                    "source_temporal_unit_ids": ["tmp_0001"],
                    "source_text_signal_ids": ["txt_0001"],
                    "source_description_ids": ["desc_0001"],
                }
            ],
            qa_drafts=[],
            max_revision_rounds=1,
        )
        assert revisions[0]["after_fields"]["evidence_refs"]["text"]["evidence_unit_ids"] == ["ev_0001"]


class TestVideoQualityScreeningOperation:
    def test_operation_type(self):
        from multimodal_data_processor.operations.filtering import VideoQualityScreeningOperation

        assert VideoQualityScreeningOperation.operation_type == OperationType.FILTERING

    def test_default_params(self):
        from multimodal_data_processor.operations.filtering import VideoQualityScreeningOperation

        op = VideoQualityScreeningOperation({})
        assert op.params.get("qae_triplets_key") == "qae_triplets"
        assert op.params.get("revisions_key") == "revisions"
        assert op.params.get("quality_mode") == "RULE_FILTER"

    def test_registry_create_operation(self):
        op = OperationRegistry.create_operation("video_quality_screening", {"quality_mode": "RULE_FILTER"})
        assert op is not None
        assert isinstance(op, Operation)


class TestVideoQualityScreeningUtils:
    def test_build_quality_records_required_tier(self):
        quality_records = build_quality_records(
            quality_mode="TIER_ASSIGN",
            qae_triplets=[
                {
                    "triplet_id": "tri_000001",
                    "question": "Q1",
                    "answer": "A1",
                    "evidence_refs": {
                        "text": {"description_ids": [], "text_signal_ids": [], "evidence_unit_ids": ["ev_0001", "ev_0002", "ev_0003"]},
                        "image": {"frame_refs": [], "sample_ids": [], "frame_paths": []},
                        "temporal": {"temporal_unit_ids": []},
                    },
                    "triplet_type": "multihop",
                    "grounding_level": "strong_grounded",
                },
                {
                    "triplet_id": "tri_000002",
                    "question": "Q2",
                    "answer": "A2",
                    "evidence_refs": {
                        "text": {"description_ids": [], "text_signal_ids": [], "evidence_unit_ids": []},
                        "image": {"frame_refs": [], "sample_ids": [], "frame_paths": []},
                        "temporal": {"temporal_unit_ids": []},
                    },
                    "triplet_type": "single_hop",
                    "grounding_level": "grounded",
                },
            ],
            revisions=[],
            required_dataset_tier="strong_grounded_qa",
        )
        decisions = {record["target_triplet_id"]: record["decision"] for record in quality_records}
        assert decisions["tri_000001"] == "keep"
        assert decisions["tri_000002"] == "drop"

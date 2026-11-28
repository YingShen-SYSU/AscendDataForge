from __future__ import annotations

import copy
import io
import importlib
import importlib.util
import sys
import types
from pathlib import Path


class _FakeRayDataset:
    def __init__(self, items):
        self._items = list(items)

    def take_all(self):
        return list(self._items)


class _FakeMultimodalDataset:
    def __init__(
        self,
        dataset,
        modalities=None,
        validation_config=None,
        **kwargs,
    ):
        self.dataset = dataset
        self.modalities = modalities
        self.validation_config = validation_config
        self.kwargs = kwargs


def _knowledge_reasoning_vqa_module(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    module_name = (
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa"
    )
    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "_"):
            monkeypatch.delitem(sys.modules, name, raising=False)

    ray_module = types.ModuleType("ray")
    ray_data_module = types.ModuleType("ray.data")
    ray_data_module.Dataset = _FakeRayDataset
    ray_data_module.from_items = _FakeRayDataset
    ray_module.data = ray_data_module
    monkeypatch.setitem(sys.modules, "ray", ray_module)
    monkeypatch.setitem(sys.modules, "ray.data", ray_data_module)

    dataset_module = types.ModuleType("multimodal_data_processor.core.dataset")
    dataset_module.MultimodalDataset = _FakeMultimodalDataset
    base_module = types.ModuleType(
        "multimodal_data_processor.operations.generation.recipes.base"
    )
    base_module.BaseSyntheticRecipeExecutor = object
    package_paths = {
        "multimodal_data_processor": repo_root / "multimodal_data_processor",
        "multimodal_data_processor.core": repo_root
        / "multimodal_data_processor"
        / "core",
        "multimodal_data_processor.operations": (
            repo_root / "multimodal_data_processor" / "operations"
        ),
        "multimodal_data_processor.operations.generation": (
            repo_root / "multimodal_data_processor" / "operations" / "generation"
        ),
        "multimodal_data_processor.operations.generation.recipes": (
            repo_root
            / "multimodal_data_processor"
            / "operations"
            / "generation"
            / "recipes"
        ),
    }
    for package_name, package_path in package_paths.items():
        package_module = types.ModuleType(package_name)
        package_module.__path__ = [str(package_path)]
        monkeypatch.setitem(sys.modules, package_name, package_module)
    monkeypatch.setitem(sys.modules, dataset_module.__name__, dataset_module)
    monkeypatch.setitem(sys.modules, base_module.__name__, base_module)

    module_path = (
        repo_root
        / "multimodal_data_processor"
        / "operations"
        / "generation"
        / "recipes"
        / "knowledge_reasoning_vqa.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _train_mini_materializer_module(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    module_name = "_train_mini_reasonvqa_materializer_under_test"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    module_path = repo_root / "scripts" / "data" / "materialize_train_mini_reasonvqa_rows.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _ExplodingKgPaths(list):
    def __iter__(self):
        raise AssertionError("precomputed candidates should avoid full kg_paths scan")


def test_reasoning_vqa_recipe_no_longer_exports_seed_row_kg_mode(monkeypatch):
    module = _knowledge_reasoning_vqa_module(monkeypatch)

    assert not hasattr(module, "ReasoningVqaKnowledgeBase")
    assert not hasattr(module, "build_reasoning_vqa_knowledge_base")
    assert "ReasoningVqaKnowledgeBase" not in module.__all__
    assert "build_reasoning_vqa_knowledge_base" not in module.__all__


def test_reasoning_vqa_implementation_is_split_into_focused_modules(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    package_name = "multimodal_data_processor.operations.generation.recipes"

    paths = importlib.import_module(f"{package_name}.knowledge_reasoning_vqa_paths")
    templates = importlib.import_module(
        f"{package_name}.knowledge_reasoning_vqa_templates"
    )
    choices = importlib.import_module(f"{package_name}.knowledge_reasoning_vqa_choices")
    exports = importlib.import_module(f"{package_name}.knowledge_reasoning_vqa_exports")

    assert callable(paths.generate_reasonvqa_row_from_wikidata_path)
    assert callable(templates.question_for_route)
    assert callable(choices.balanced_answer_view)
    assert callable(exports.write_reasonvqa_exports)


def test_legacy_literal_distractors_use_other_values_from_same_property(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    paths = [
        _path_answer("P225", "Ptilotula penicillata"),
        _path_answer("P225", "Meliphagidae"),
        _path_answer("P225", "Animalia"),
        _path_answer("P225", "Chordata"),
        _path_answer("P1843", "White-plumed Honeyeater"),
    ]

    options = choices.typed_answer_options(
        answer="Ptilotula penicillata",
        answer_type="literal",
        property_id="P225",
        kg_paths=paths,
        negative_strategy="same_route_property",
    )

    assert options == [
        "Ptilotula penicillata",
        "Meliphagidae",
        "Animalia",
        "Chordata",
    ]


def test_taxonomy_hard_distractors_do_not_use_far_same_route_fallback(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    reference = _inat_route_path_answer(
        ["P225"],
        "Ranunculus californicus",
        root_qid="Q1",
        genus="Ranunculus",
        family="Ranunculaceae",
        order="Ranunculales",
    )
    paths = [
        reference,
        _inat_route_path_answer(
            ["P225"],
            "Clematis vitalba",
            root_qid="Q2",
            genus="Clematis",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Quercus falcata",
            root_qid="Q3",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Cocos nucifera",
            root_qid="Q4",
            genus="Cocos",
            family="Arecaceae",
            order="Arecales",
        ),
    ]

    try:
        choices.typed_answer_options(
            answer="Ranunculus californicus",
            answer_type="literal",
            property_id="P225",
            kg_paths=paths,
            reference_path_record=reference,
            negative_strategy="wikidata_taxonomy_neighbors",
            max_taxonomy_distance="family",
        )
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected strict taxonomy-hard choices to reject far fallback.")

    assert "Not enough typed distractors" in message


def test_taxonomy_hard_distractors_use_external_wikidata_neighbor_candidates(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    reference = _inat_route_path_answer(
        ["P225"],
        "Ranunculus californicus",
        root_qid="Q1",
        genus="Ranunculus",
        family="Ranunculaceae",
        order="Ranunculales",
    )

    options = choices.typed_answer_options(
        answer="Ranunculus californicus",
        answer_type="literal",
        property_id="P225",
        kg_paths=[reference],
        reference_path_record=reference,
        candidate_values=[
            {"label": "Ranunculus repens", "relation": "same_genus"},
            {"label": "Ranunculus acris", "relation": "same_genus"},
            {"label": "Clematis vitalba", "relation": "same_family"},
            {"label": "Quercus falcata", "relation": "far"},
        ],
        negative_strategy="wikidata_taxonomy_neighbors",
        max_taxonomy_distance="family",
    )

    assert options == [
        "Ranunculus californicus",
        "Ranunculus repens",
        "Ranunculus acris",
        "Clematis vitalba",
    ]


def test_taxonomy_candidate_values_short_circuit_full_path_scan(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    reference = _inat_route_path_answer(
        ["P225"],
        "Ranunculus californicus",
        root_qid="Q1",
        genus="Ranunculus",
        family="Ranunculaceae",
        order="Ranunculales",
    )

    options = choices.typed_answer_options(
        answer="Ranunculus californicus",
        answer_type="literal",
        property_id="P225",
        kg_paths=_ExplodingKgPaths([reference]),
        reference_path_record=reference,
        candidate_values=[
            {"label": "Ranunculus repens", "relation": "same_genus"},
            {"label": "Ranunculus acris", "relation": "same_genus"},
            {"label": "Clematis vitalba", "relation": "same_family"},
        ],
        negative_strategy="wikidata_taxonomy_neighbors",
        max_taxonomy_distance="family",
    )

    assert options == [
        "Ranunculus californicus",
        "Ranunculus repens",
        "Ranunculus acris",
        "Clematis vitalba",
    ]


def test_materializer_attaches_taxonomy_choice_candidates(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    materializer = _train_mini_materializer_module(monkeypatch)
    paths = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_paths"
    )
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    records = [
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus californicus",
            root_qid="Q1",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus repens",
            root_qid="Q2",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus acris",
            root_qid="Q3",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Clematis vitalba",
            root_qid="Q4",
            genus="Clematis",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Quercus falcata",
            root_qid="Q5",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
    ]

    materializer.attach_choice_candidates(records, candidate_limit=4)

    candidates = paths.choice_candidates(records[0], ["P225"])
    by_label = {candidate["label"]: candidate for candidate in candidates}
    assert by_label["Ranunculus repens"]["relation"] == "same_genus"
    assert by_label["Ranunculus acris"]["relation"] == "same_genus"
    assert by_label["Clematis vitalba"]["relation"] == "same_family"
    assert by_label["Quercus falcata"]["relation"] == "same_class"
    assert all(candidate["property_id"] == "P225" for candidate in candidates)

    options = choices.typed_answer_options(
        answer="Ranunculus californicus",
        answer_type="literal",
        property_id="P225",
        kg_paths=[],
        reference_path_record=records[0],
        candidate_values=candidates,
        negative_strategy="wikidata_taxonomy_neighbors",
        max_taxonomy_distance="family",
    )

    assert options == [
        "Ranunculus californicus",
        "Ranunculus repens",
        "Ranunculus acris",
        "Clematis vitalba",
    ]


def test_materializer_choice_candidate_sort_is_stable_for_tied_labels(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    materializer = _train_mini_materializer_module(monkeypatch)
    records = [
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus californicus",
            root_qid="Q1",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus repens",
            root_qid="Q2",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus repens",
            root_qid="Q3",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus acris",
            root_qid="Q4",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Clematis vitalba",
            root_qid="Q5",
            genus="Clematis",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
    ]
    records[1]["final_answer"]["qid"] = "Q_DUP_A"
    records[2]["final_answer"]["qid"] = "Q_DUP_B"

    materializer.attach_choice_candidates(records, candidate_limit=4)

    assert len(records[0]["choice_candidates"]) == 4


def test_materializer_parallel_choice_candidates_match_sequential(
    monkeypatch,
    tmp_path,
):
    _knowledge_reasoning_vqa_module(monkeypatch)
    materializer = _train_mini_materializer_module(monkeypatch)
    records = [
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus californicus",
            root_qid="Q1",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus repens",
            root_qid="Q2",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus acris",
            root_qid="Q3",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Clematis vitalba",
            root_qid="Q4",
            genus="Clematis",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Quercus falcata",
            root_qid="Q5",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
    ]
    sequential = copy.deepcopy(records)
    parallel = copy.deepcopy(records)
    progress_stream = io.StringIO()

    materializer.attach_choice_candidates(sequential, candidate_limit=4)
    stats = materializer.attach_choice_candidates_parallel(
        parallel,
        num_workers=2,
        candidate_limit=4,
        output_dir=tmp_path,
        progress_stream=progress_stream,
        progress_interval_seconds=0,
    )

    assert parallel == sequential
    assert stats["result_transport"] == "jsonl_files"
    assert stats["tasks"] > 1
    assert stats["attached_records"] == len(records)
    progress_text = progress_stream.getvalue()
    assert "Choice candidate index" in progress_text
    assert "Choice candidates" in progress_text
    assert "5/5" in progress_text


def test_materializer_parallel_qa_generation_matches_sequential(monkeypatch, tmp_path):
    _knowledge_reasoning_vqa_module(monkeypatch)
    paths_module = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_paths"
    )
    materializer = _train_mini_materializer_module(monkeypatch)
    path_records = [
        _path_answer("P225", "Ameiurus nebulosus"),
        _path_answer("P225", "Ptilotula penicillata"),
        _path_answer("P225", "Ranunculus californicus"),
        _path_answer("P225", "Corvus albus"),
    ]
    materializer.assign_question_ids(path_records)
    config = {
        "export_dir": str(tmp_path),
        "image_source": "iNaturalist2021",
        "category_ids_by_property": {"P225": [8]},
        "difficulty_policy": {"negative_strategy": "same_route_property"},
    }
    kwargs = {
        "paths_module": paths_module,
        "path_records": path_records,
        "config": config,
        "recipe": "knowledge_reasoning_vqa",
        "generator_prompt_version": "reasonvqa-template-v1",
        "schema_version": "synthetic-reasonvqa-v1",
        "params": {"filter_versions": ["wikidata-path-v1"]},
    }
    progress_stream = io.StringIO()

    sequential = materializer.generate_reasonvqa_rows_parallel(**kwargs, num_workers=1)
    parallel = materializer.generate_reasonvqa_rows_parallel(
        **kwargs,
        num_workers=2,
        progress_stream=progress_stream,
        progress_interval_seconds=0,
    )

    assert parallel == sequential
    progress_text = progress_stream.getvalue()
    assert "QA generation" in progress_text
    assert "4/4" in progress_text
    assert "ETA" in progress_text


def test_materializer_parallel_qa_generation_uses_file_backed_row_shards(
    monkeypatch,
    tmp_path,
):
    _knowledge_reasoning_vqa_module(monkeypatch)
    paths_module = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_paths"
    )
    materializer = _train_mini_materializer_module(monkeypatch)
    path_records = [
        _path_answer("P225", "Ameiurus nebulosus"),
        _path_answer("P225", "Ptilotula penicillata"),
        _path_answer("P225", "Ranunculus californicus"),
        _path_answer("P225", "Corvus albus"),
    ]
    materializer.assign_question_ids(path_records)
    config = {
        "export_dir": str(tmp_path),
        "image_source": "iNaturalist2021",
        "category_ids_by_property": {"P225": [8]},
        "difficulty_policy": {"negative_strategy": "same_route_property"},
    }
    stale_shard_dir = tmp_path / "_qa_row_shards"
    stale_shard_dir.mkdir()
    (stale_shard_dir / "stale.jsonl").write_text("stale\n", encoding="utf-8")
    kwargs = {
        "paths_module": paths_module,
        "path_records": path_records,
        "config": config,
        "recipe": "knowledge_reasoning_vqa",
        "generator_prompt_version": "reasonvqa-template-v1",
        "schema_version": "synthetic-reasonvqa-v1",
        "params": {"filter_versions": ["wikidata-path-v1"]},
    }

    sequential = materializer.generate_reasonvqa_rows_parallel(**kwargs, num_workers=1)
    parallel = materializer.generate_reasonvqa_rows_parallel(**kwargs, num_workers=2)

    assert parallel == sequential
    assert not stale_shard_dir.exists()


def test_materializer_parallel_qa_generation_uses_shared_choice_candidate_index(
    monkeypatch,
    tmp_path,
):
    _knowledge_reasoning_vqa_module(monkeypatch)
    paths_module = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_paths"
    )
    materializer = _train_mini_materializer_module(monkeypatch)
    path_records = [
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus californicus",
            root_qid="Q1",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus repens",
            root_qid="Q2",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus acris",
            root_qid="Q3",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Clematis vitalba",
            root_qid="Q4",
            genus="Clematis",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
    ]
    materializer.assign_question_ids(path_records)
    index_progress = io.StringIO()
    choice_indices, index_stats = materializer.build_choice_candidate_indices(
        path_records,
        progress_stream=index_progress,
        progress_interval_seconds=0,
    )
    progress_stream = io.StringIO()

    rows = materializer.generate_reasonvqa_rows_parallel(
        paths_module=paths_module,
        path_records=path_records,
        config={
            "export_dir": str(tmp_path),
            "image_source": "iNaturalist2021",
            "category_ids_by_property": {"P225": [8]},
            "difficulty_policy": {
                "negative_strategy": "wikidata_taxonomy_neighbors",
                "max_taxonomy_distance": "family",
                "drop_rows_without_hard_negatives": True,
            },
        },
        recipe="knowledge_reasoning_vqa",
        generator_prompt_version="reasonvqa-template-v1",
        schema_version="synthetic-reasonvqa-v1",
        params={"filter_versions": ["wikidata-path-v1"]},
        num_workers=2,
        progress_stream=progress_stream,
        progress_interval_seconds=0,
        choice_candidate_indices_by_route=choice_indices,
    )

    assert index_stats["result_transport"] == "shared_fork_index"
    assert "Choice candidate index" in index_progress.getvalue()
    assert all("choice_candidates" not in path for path in path_records)
    assert len(rows) == 4
    assert all(len(row["answers"]) == 4 for row in rows)
    assert all(row.get("choice_candidates") for row in rows)
    assert "QA generation" in progress_stream.getvalue()


def test_materializer_binds_extracted_image_dir(monkeypatch, tmp_path):
    materializer = _train_mini_materializer_module(monkeypatch)
    image_root = tmp_path / "iNaturalist"
    image = {
        "id": 101,
        "file_name": "train_mini/class/example.jpg",
        "annotation": {"id": 5},
    }
    root_record = {
        "root_concept": {
            "wikidata_qid": "Q1",
            "wikidata_uri": "http://www.wikidata.org/entity/Q1",
            "label": "Example species",
            "taxon_name": "Example species",
        },
        "inaturalist": {
            "category_id": 7,
            "scientific_name": "Example species",
            "common_name": "Example",
        },
    }
    claim = {
        "root": {"qid": "Q1", "uri": "http://www.wikidata.org/entity/Q1", "label": "Example species"},
        "property": {"id": "P225", "label": "taxon name"},
        "value": {"type": "literal", "value": "Example species", "label": "Example species"},
    }

    record = materializer.build_path_record(
        root_record=root_record,
        image=image,
        image_archive=Path("/archive/train_mini.tar.gz"),
        image_dir=image_root,
        output_dir=tmp_path / "out",
        claim_path=[claim],
        route=["P225"],
        label_by_qid={"Q1": "Example species"},
        property_metadata={},
        negative_strategy="same_route_property",
        keep_qid_label_final_answers=False,
    )

    assert record["image"]["image_path"] == str(
        image_root / "train_mini/class/example.jpg"
    )


def test_materializer_parallel_route_generation_matches_sequential(monkeypatch, tmp_path):
    materializer = _train_mini_materializer_module(monkeypatch)
    root_record = {
        "root_concept": {
            "wikidata_qid": "Q1",
            "wikidata_uri": "http://www.wikidata.org/entity/Q1",
            "label": "Example species",
            "taxon_name": "Example species",
        },
        "inaturalist": {
            "category_id": 7,
            "scientific_name": "Example species",
            "common_name": "Example",
        },
    }
    train_mini = {
        "images_by_category": {
            7: [
                {
                    "id": 101,
                    "file_name": "train_mini/class/example.jpg",
                    "annotation": {"id": 5},
                }
            ]
        }
    }
    claims = [
        {
            "root": {"qid": "Q1", "uri": "http://www.wikidata.org/entity/Q1", "label": "Example species"},
            "property": {"id": "P225", "label": "taxon name"},
            "value": {"type": "literal", "value": "Example species", "label": "Example species"},
        }
    ]
    kwargs = {
        "roots": [root_record],
        "train_mini": train_mini,
        "direct_claims": claims,
        "depth2_claims": [],
        "depth3_claims": [],
        "label_by_qid": {"Q1": "Example species"},
        "property_metadata": {},
        "routes": [{"route": ["P225"], "hop": 1, "route_key": "P225"}],
        "output_dir": tmp_path / "out",
        "image_archive": Path("/archive/train_mini.tar.gz"),
        "image_dir": tmp_path / "iNaturalist",
        "images_per_root": 1,
        "max_paths_per_route": 0,
        "negative_strategy": "same_route_property",
        "keep_qid_label_final_answers": False,
    }

    sequential = materializer.materialize_path_records(**kwargs, num_workers=1)
    parallel = materializer.materialize_path_records(**kwargs, num_workers=2)

    assert parallel["path_records"] == sequential["path_records"]
    assert parallel["route_counts"] == sequential["route_counts"]
    assert parallel["stats"] == sequential["stats"]


def test_materializer_shards_full_parallel_route_generation_by_roots(
    monkeypatch,
    tmp_path,
):
    materializer = _train_mini_materializer_module(monkeypatch)
    roots = []
    train_mini = {"images_by_category": {}}
    claims = []
    for index in range(8):
        qid = f"Q{index}"
        category_id = 70 + index
        species = f"Example species {index}"
        roots.append(
            {
                "root_concept": {
                    "wikidata_qid": qid,
                    "wikidata_uri": f"http://www.wikidata.org/entity/{qid}",
                    "label": species,
                    "taxon_name": species,
                },
                "inaturalist": {
                    "category_id": category_id,
                    "scientific_name": species,
                    "common_name": species,
                },
            }
        )
        train_mini["images_by_category"][category_id] = [
            {
                "id": 700 + index,
                "file_name": f"train_mini/class/example-{index}.jpg",
                "annotation": {"id": index},
            }
        ]
        claims.append(
            {
                "root": {
                    "qid": qid,
                    "uri": f"http://www.wikidata.org/entity/{qid}",
                    "label": species,
                },
                "property": {"id": "P225", "label": "taxon name"},
                "value": {"type": "literal", "value": species, "label": species},
            }
        )
    kwargs = {
        "roots": roots,
        "train_mini": train_mini,
        "direct_claims": claims,
        "depth2_claims": [],
        "depth3_claims": [],
        "label_by_qid": {f"Q{index}": f"Example species {index}" for index in range(8)},
        "property_metadata": {},
        "routes": [{"route": ["P225"], "hop": 1, "route_key": "P225"}],
        "output_dir": tmp_path / "out",
        "image_archive": Path("/archive/train_mini.tar.gz"),
        "image_dir": tmp_path / "iNaturalist",
        "images_per_root": 1,
        "max_paths_per_route": 0,
        "negative_strategy": "same_route_property",
        "keep_qid_label_final_answers": False,
    }

    sequential = materializer.materialize_path_records(**kwargs, num_workers=1)
    progress_stream = io.StringIO()
    parallel = materializer.materialize_path_records(
        **kwargs,
        num_workers=4,
        progress_stream=progress_stream,
        progress_interval_seconds=0,
    )

    assert parallel["path_records"] == sequential["path_records"]
    assert parallel["route_counts"] == sequential["route_counts"]
    assert parallel["stats"] == sequential["stats"]
    assert parallel["execution"]["materialization_tasks"] > 1
    assert parallel["execution"]["route_result_transport"] == "jsonl_files"
    progress_text = progress_stream.getvalue()
    assert "Path materialization" in progress_text
    assert "4/4" in progress_text


def test_typed_literal_distractors_can_match_reference_route(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    paths = [
        _path_answer("P225", "Ranunculus californicus"),
        _path_answer("P225", "Quercus falcata"),
        _route_path_answer(["P171", "P225"], "Ranunculus"),
        _route_path_answer(["P171", "P225"], "Quercus"),
        _route_path_answer(["P171", "P171", "P225"], "Ranunculeae"),
        _route_path_answer(["P171", "P171", "P225"], "Fagaceae"),
        _route_path_answer(["P171", "P171", "P225"], "Noctuidae"),
        _route_path_answer(["P171", "P171", "P225"], "Geometridae"),
    ]

    options = choices.typed_answer_options(
        answer="Ranunculeae",
        answer_type="literal",
        property_id="P225",
        kg_paths=paths,
        reference_path_record=paths[4],
    )

    assert options[0] == "Ranunculeae"
    assert set(options[1:]) == {"Fagaceae", "Noctuidae", "Geometridae"}


def test_typed_common_name_distractors_match_answer_shape_when_possible(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    route = ["P171", "P171", "P1843"]
    paths = [
        _route_path_answer(route, "Beech Family"),
        _route_path_answer(route, "Storksbill family"),
        _route_path_answer(route, "viola family"),
        _route_path_answer(route, "Cypress family"),
        _route_path_answer(route, "Grass moth"),
        _route_path_answer(route, "Typical pigeons"),
    ]

    options = choices.typed_answer_options(
        answer="Beech Family",
        answer_type="literal",
        property_id="P1843",
        kg_paths=paths,
        reference_path_record=paths[0],
    )

    assert options[0] == "Beech Family"
    assert all("family" in option.casefold() for option in options[1:])


def test_typed_literal_distractors_prioritize_same_genus_and_family(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    reference = _inat_route_path_answer(
        ["P225"],
        "Ranunculus californicus",
        root_qid="Q1",
        genus="Ranunculus",
        family="Ranunculaceae",
        order="Ranunculales",
    )
    paths = [
        reference,
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus repens",
            root_qid="Q2",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Ranunculus acris",
            root_qid="Q3",
            genus="Ranunculus",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Clematis vitalba",
            root_qid="Q4",
            genus="Clematis",
            family="Ranunculaceae",
            order="Ranunculales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Quercus falcata",
            root_qid="Q5",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
        _inat_route_path_answer(
            ["P225"],
            "Cocos nucifera",
            root_qid="Q6",
            genus="Cocos",
            family="Arecaceae",
            order="Arecales",
        ),
    ]

    options = choices.typed_answer_options(
        answer="Ranunculus californicus",
        answer_type="literal",
        property_id="P225",
        kg_paths=paths,
        reference_path_record=reference,
    )

    assert options[0] == "Ranunculus californicus"
    assert set(options[1:]) == {
        "Ranunculus repens",
        "Ranunculus acris",
        "Clematis vitalba",
    }


def test_typed_common_name_distractors_exclude_same_final_target_aliases(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    reference = _inat_route_path_answer(
        ["P1843"],
        "Southern Red Oak",
        root_qid="Q1",
        genus="Quercus",
        family="Fagaceae",
        order="Fagales",
    )
    paths = [
        reference,
        _inat_route_path_answer(
            ["P1843"],
            "Spanish Oak",
            root_qid="Q1",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
        _inat_route_path_answer(
            ["P1843"],
            "Shumard Oak",
            root_qid="Q2",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
        _inat_route_path_answer(
            ["P1843"],
            "Black Oak",
            root_qid="Q3",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
        _inat_route_path_answer(
            ["P1843"],
            "White Oak",
            root_qid="Q4",
            genus="Quercus",
            family="Fagaceae",
            order="Fagales",
        ),
        _inat_route_path_answer(
            ["P1843"],
            "Coconut Palm",
            root_qid="Q5",
            genus="Cocos",
            family="Arecaceae",
            order="Arecales",
        ),
    ]

    options = choices.typed_answer_options(
        answer="Southern Red Oak",
        answer_type="literal",
        property_id="P1843",
        kg_paths=paths,
        reference_path_record=reference,
    )

    assert "Spanish Oak" not in options
    assert set(options[1:]) == {"Shumard Oak", "Black Oak", "White Oak"}


def test_typed_fixed_distractors_use_closed_iucn_status_set(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )

    options = choices.typed_answer_options(
        answer="least concern",
        answer_type="fixed",
        property_id="P141",
    )

    assert options == [
        "least concern",
        "near threatened",
        "vulnerable",
        "endangered",
    ]


def test_typed_concept_distractors_use_same_route_entity_values(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )
    route = ["P9714", "P17"]
    paths = [
        _concept_route_path_answer(route, "Brazil", "Q155"),
        _concept_route_path_answer(route, "China", "Q148"),
        _concept_route_path_answer(route, "United States", "Q30"),
        _concept_route_path_answer(route, "Japan", "Q17"),
        _concept_route_path_answer(["P9714", "P30"], "South America", "Q18"),
    ]

    options = choices.typed_answer_options(
        answer="Brazil",
        answer_type="concept",
        property_id="P17",
        kg_paths=paths,
        reference_path_record=paths[0],
        negative_strategy="same_route_property",
    )

    assert options[0] == "Brazil"
    assert set(options[1:]) == {"China", "United States", "Japan"}
    assert "South America" not in options


def test_typed_number_distractors_perturb_numeric_answer(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )

    options = choices.typed_answer_options(
        answer="42",
        answer_type="number",
        property_id="P2048",
    )

    assert options == ["42", "41", "43", "44"]


def test_typed_date_distractors_perturb_nearby_years(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )

    options = choices.typed_answer_options(
        answer="2020",
        answer_type="date",
        property_id="P571",
    )

    assert options == ["2020", "2019", "2021", "2018"]


def test_external_id_answers_are_not_used_for_typed_qa(monkeypatch):
    _knowledge_reasoning_vqa_module(monkeypatch)
    choices = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_choices"
    )

    try:
        choices.typed_answer_options(
            answer="508976",
            answer_type="external_id",
            property_id="P3151",
        )
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected external-id answers to be rejected.")

    assert "external-id answers are not used for QA" in message


def test_path_generator_renders_recursive_question_from_wikidata_path(monkeypatch, tmp_path):
    _knowledge_reasoning_vqa_module(monkeypatch)
    paths_module = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_paths"
    )
    paths = [
        _path_answer("P225", "Ameiurus nebulosus"),
        _path_answer("P225", "Ptilotula penicillata"),
        _path_answer("P225", "Ranunculus californicus"),
        _path_answer("P225", "Corvus albus"),
        _route_path_answer(["P171", "P171", "P225"], "Sturnidae"),
        _route_path_answer(["P171", "P171", "P225"], "Passeridae"),
        _route_path_answer(["P171", "P171", "P225"], "Accipitridae"),
        _three_hop_path(),
    ]

    row = paths_module.generate_reasonvqa_row_from_wikidata_path(
        path_record=paths[-1],
        all_path_records=paths,
        row_index=4,
        config={
            "export_dir": str(tmp_path),
            "image_source": "iNaturalist2021",
            "template_version": "inat-reasonvqa-template-v1",
            "difficulty_policy": {"negative_strategy": "same_route_property"},
            "category_ids_by_property": {"P225": [8]},
            "visual_anchor_template": "this {root_entity_type}",
            "question_templates": {
                "P171": {
                    "main": "What is the parent taxon of {subject}?",
                    "sub_clause": "the parent taxon of {subject}",
                },
                "P225": {
                    "main": "What is the scientific name of {subject}?",
                    "sub_clause": "the scientific name of {subject}",
                },
            },
        },
        recipe="knowledge_reasoning_vqa",
        generator_prompt_version="reasonvqa-template-v1",
        schema_version="synthetic-reasonvqa-v1",
        params={"filter_versions": ["wikidata-path-v1"], "intended_split": "eval"},
    )

    assert row["question"] == (
        "What is the scientific name of the taxonomic group two levels above "
        "this species?"
    )
    assert row["program_answer"] == "Corvidae"
    assert row["answers"][row["correct"].index(1)] == "Corvidae"
    assert row["categories"] == [8]
    assert row["route"] == ["Pied Crow", "Corvus", "Corvidae", "Corvidae"]
    assert row["provenance"]["filter_versions"] == ["wikidata-path-v1"]
    assert row["provenance"]["intended_split"] == "eval"


def test_path_generator_uses_inaturalist_default_templates(monkeypatch, tmp_path):
    _knowledge_reasoning_vqa_module(monkeypatch)
    paths_module = importlib.import_module(
        "multimodal_data_processor.operations.generation.recipes."
        "knowledge_reasoning_vqa_paths"
    )
    paths = [
        _path_answer("P225", "Ameiurus nebulosus"),
        _path_answer("P225", "Ptilotula penicillata"),
        _path_answer("P225", "Ranunculus californicus"),
        _path_answer("P225", "Corvus albus"),
    ]

    row = paths_module.generate_reasonvqa_row_from_wikidata_path(
        path_record=paths[0],
        all_path_records=paths,
        row_index=0,
        config={
            "export_dir": str(tmp_path),
            "image_source": "iNaturalist2021",
            "category_ids_by_property": {"P225": [8]},
            "difficulty_policy": {"negative_strategy": "same_route_property"},
        },
        recipe="knowledge_reasoning_vqa",
        generator_prompt_version="reasonvqa-template-v1",
        schema_version="synthetic-reasonvqa-v1",
        params={},
    )

    assert row["question"] == (
        "What is the scientific name of the species shown in the image?"
    )
    assert row["provenance"]["template_version"] == "inat-reasonvqa-template-v1"
    assert row["materialization_result"]["global_metrics"]["total_qa_units"] == 1
    assert row["qa_units"][0]["unit_id"] == "krvqa_unit_000000"
    assert row["qa_units"][0]["question"] == row["question"]
    assert row["qae_triplets"][0]["source_unit_id"] == "krvqa_unit_000000"


def test_recipe_executor_consumes_wikidata_path_rows_directly(monkeypatch, tmp_path):
    module = _knowledge_reasoning_vqa_module(monkeypatch)
    executor = module.KnowledgeReasoningVqaRecipeExecutor.__new__(
        module.KnowledgeReasoningVqaRecipeExecutor
    )
    executor.recipe = "knowledge_reasoning_vqa"
    executor.generator_prompt_version = "reasonvqa-template-v1"
    executor.schema_version = "synthetic-reasonvqa-v1"
    executor.params = {"filter_versions": ["wikidata-path-v1"]}
    executor.section_config = lambda name: {
        "export_dir": str(tmp_path),
        "export_enabled": False,
        "image_source": "iNaturalist2021",
        "template_version": "inat-reasonvqa-template-v1",
        "category_ids_by_property": {"P225": [8]},
        "difficulty_policy": {"negative_strategy": "same_route_property"},
        "visual_anchor_template": "this {root_entity_type}",
        "question_templates": {
            "P171": {
                "main": "What is the parent taxon of {subject}?",
                "sub_clause": "the parent taxon of {subject}",
            },
            "P225": {
                "main": "What is the scientific name of {subject}?",
                "sub_clause": "the scientific name of {subject}",
            },
        },
    }
    paths = [
        _path_answer("P225", "Ameiurus nebulosus"),
        _path_answer("P225", "Ptilotula penicillata"),
        _path_answer("P225", "Ranunculus californicus"),
        _path_answer("P225", "Corvus albus"),
    ]
    dataset = module.MultimodalDataset(
        module.ray.data.from_items(paths),
        modalities=["image", "text"],
    )

    result = executor.execute(dataset)
    rows = result.dataset.take_all()

    assert len(rows) == 4
    assert rows[0]["program_answer"] == "Ameiurus nebulosus"
    assert rows[0]["question"] == "What is the scientific name of this species?"
    assert rows[0]["provenance"]["kg_adapter"] == "wikidata_sparql_whitelist_paths"


def _path_answer(property_id: str, answer: str) -> dict[str, object]:
    root = {
        "qid": f"Q_{answer}",
        "uri": f"http://www.wikidata.org/entity/Q_{answer}",
        "label": answer,
    }
    triple = _claim_triple(
        root=root,
        property_id=property_id,
        property_label="taxon name",
        property_group="literal",
        answer_type="literal",
        tail={"type": "literal", "value": answer, "label": answer},
    )
    return _path_record(root=root, path=[triple], image_id=1, scientific_name=answer)


def _route_path_answer(route_properties: list[str], answer: str) -> dict[str, object]:
    root = {
        "qid": f"Q_root_{answer}",
        "uri": f"http://www.wikidata.org/entity/Q_root_{answer}",
        "label": f"{answer} species",
    }
    path = []
    current_root = root
    for index, property_id in enumerate(route_properties):
        is_final = index == len(route_properties) - 1
        tail = (
            {"type": "literal", "value": answer, "label": answer}
            if is_final
            else {
                "type": "wikidata_entity",
                "qid": f"Q_{answer}_{index}",
                "label": f"{answer} parent {index}",
            }
        )
        path.append(
            _claim_triple(
                root=current_root,
                property_id=property_id,
                property_label=(
                    "taxon name"
                    if property_id == "P225"
                    else "taxon common name"
                    if property_id == "P1843"
                    else "parent taxon"
                ),
                property_group="literal" if is_final else "taxonomy",
                answer_type="literal" if is_final else "concept",
                tail=tail,
            )
        )
        if not is_final:
            current_root = {
                "qid": str(tail["qid"]),
                "uri": f"http://www.wikidata.org/entity/{tail['qid']}",
                "label": str(tail["label"]),
            }
    return _path_record(
        root=root,
        path=path,
        image_id=len(answer) + len(route_properties),
        scientific_name=f"{answer} species",
    )


def _concept_route_path_answer(
    route_properties: list[str],
    answer: str,
    answer_qid: str,
) -> dict[str, object]:
    root = {
        "qid": f"Q_root_{answer_qid}",
        "uri": f"http://www.wikidata.org/entity/Q_root_{answer_qid}",
        "label": f"{answer} species",
    }
    path = []
    current_root = root
    for index, property_id in enumerate(route_properties):
        is_final = index == len(route_properties) - 1
        tail = (
            {
                "type": "wikidata_entity",
                "qid": answer_qid,
                "label": answer,
            }
            if is_final
            else {
                "type": "wikidata_entity",
                "qid": f"Q_mid_{answer_qid}_{index}",
                "label": f"{answer} range {index}",
            }
        )
        path.append(
            _claim_triple(
                root=current_root,
                property_id=property_id,
                property_label=(
                    "country"
                    if property_id == "P17"
                    else "continent"
                    if property_id == "P30"
                    else "taxon range"
                ),
                property_group="geography",
                answer_type="concept",
                tail=tail,
            )
        )
        if not is_final:
            current_root = {
                "qid": str(tail["qid"]),
                "uri": f"http://www.wikidata.org/entity/{tail['qid']}",
                "label": str(tail["label"]),
            }
    return _path_record(
        root=root,
        path=path,
        image_id=len(answer) + len(route_properties),
        scientific_name=f"{answer} species",
    )


def _inat_route_path_answer(
    route_properties: list[str],
    answer: str,
    *,
    root_qid: str,
    genus: str,
    family: str,
    order: str,
) -> dict[str, object]:
    record = _route_path_answer(route_properties, answer)
    record["root"] = {
        "qid": root_qid,
        "uri": f"http://www.wikidata.org/entity/{root_qid}",
        "label": answer,
    }
    record["root_concept"]["wikidata_qid"] = root_qid
    record["root_concept"]["wikidata_uri"] = f"http://www.wikidata.org/entity/{root_qid}"
    record["root_concept"]["label"] = answer
    record["root_concept"]["taxon_name"] = (
        answer if route_properties == ["P225"] else f"{genus} example"
    )
    record["inaturalist"]["scientific_name"] = record["root_concept"]["taxon_name"]
    record["inaturalist"]["taxonomy"] = {
        "kingdom": "Plantae",
        "phylum": "Tracheophyta",
        "class": "Magnoliopsida",
        "order": order,
        "family": family,
        "genus": genus,
    }
    return record


def _three_hop_path() -> dict[str, object]:
    root = {"qid": "Q200", "uri": "http://www.wikidata.org/entity/Q200", "label": "Pied Crow"}
    path = [
        _claim_triple(
            root=root,
            property_id="P171",
            property_label="parent taxon",
            property_group="taxonomy",
            answer_type="concept",
            tail={"type": "wikidata_entity", "qid": "Q201", "label": "Corvus"},
        ),
        _claim_triple(
            root={"qid": "Q201", "uri": "http://www.wikidata.org/entity/Q201", "label": "Corvus"},
            property_id="P171",
            property_label="parent taxon",
            property_group="taxonomy",
            answer_type="concept",
            tail={"type": "wikidata_entity", "qid": "Q202", "label": "Corvidae"},
        ),
        _claim_triple(
            root={"qid": "Q202", "uri": "http://www.wikidata.org/entity/Q202", "label": "Corvidae"},
            property_id="P225",
            property_label="taxon name",
            property_group="literal",
            answer_type="literal",
            tail={"type": "literal", "value": "Corvidae", "label": "Corvidae"},
        ),
    ]
    return _path_record(
        root=root,
        path=path,
        image_id=200,
        scientific_name="Corvus albus",
    )


def _claim_triple(
    *,
    root: dict[str, str],
    property_id: str,
    property_label: str,
    property_group: str,
    answer_type: str,
    tail: dict[str, str],
) -> dict[str, object]:
    return {
        "root": root,
        "property": {
            "id": property_id,
            "label": property_label,
            "group": property_group,
            "answer_type": answer_type,
        },
        "tail": tail,
        "triple": {
            "subject": root["qid"],
            "predicate": property_id,
            "object": tail.get("qid") or tail.get("value") or tail.get("label"),
        },
    }


def _path_record(
    *,
    root: dict[str, str],
    path: list[dict[str, object]],
    image_id: int,
    scientific_name: str,
) -> dict[str, object]:
    return {
        "root": root,
        "path": path,
        "hop": len(path),
        "route_properties": [triple["property"]["id"] for triple in path],
        "route_qids": [root["qid"]],
        "final_answer": path[-1]["tail"],
        "source": "wikidata_sparql_whitelist_paths",
        "root_concept": {
            "wikidata_qid": root["qid"],
            "wikidata_uri": root["uri"],
            "label": root["label"],
            "taxon_name": scientific_name,
            "taxon_rank": "species",
            "linking_method": "wikidata_taxon",
        },
        "inaturalist": {
            "annotation_id": image_id,
            "scientific_name": scientific_name,
            "common_name": scientific_name,
        },
        "image": {
            "image_id": image_id,
            "file_name": f"val/demo/{image_id}.jpg",
            "url": f"https://example.test/val/demo/{image_id}.jpg",
        },
    }

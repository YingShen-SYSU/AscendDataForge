from __future__ import annotations

import copy
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest


def _prepare_module():
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "scripts" / "data" / "prepare_inaturalist_reasonvqa_eval.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_inaturalist_reasonvqa_eval",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _template_module():
    repo_root = Path(__file__).resolve().parents[1]
    module_path = (
        repo_root
        / "multimodal_data_processor"
        / "operations"
        / "generation"
        / "recipes"
        / "knowledge_reasoning_vqa_inaturalist_templates.py"
    )
    spec = importlib.util.spec_from_file_location(
        "knowledge_reasoning_vqa_inaturalist_templates",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _quality_module():
    repo_root = Path(__file__).resolve().parents[1]
    module_path = (
        repo_root / "scripts" / "data" / "validate_train_mini_reasonvqa_quality.py"
    )
    spec = importlib.util.spec_from_file_location(
        "validate_train_mini_reasonvqa_quality_for_image_binding",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_bind_local_image_paths_updates_top_level_and_nested_references(tmp_path):
    module = _prepare_module()
    row = {
        "image": {
            "file_name": "val/species/example.jpg",
            "image_path": "old/path.jpg",
            "url": "old://val-image",
        },
        "image_path": "old/path.jpg",
        "image_url": "val/species/example.jpg",
        "evidence_refs": {
            "image": {
                "image_path": "old/path.jpg",
                "image_url": "val/species/example.jpg",
            }
        },
        "qae_triplets": [
            {
                "evidence_refs": {
                    "image": {
                        "image_path": "old/path.jpg",
                        "image_url": "val/species/example.jpg",
                    }
                }
            }
        ],
        "qa_units": [
            {
                "evidence_refs": {
                    "image": {
                        "image_path": "old/path.jpg",
                        "image_url": "val/species/example.jpg",
                    }
                }
            }
        ],
        "provenance": {
            "source_uri_or_hash": "val/species/example.jpg",
            "image_source": {"url": "val/species/example.jpg"},
            "evidence_refs": {
                "image": {
                    "image_path": "old/provenance/path.jpg",
                    "image_url": "old://provenance-val-image",
                }
            },
        },
    }
    original = copy.deepcopy(row)

    [bound] = module.bind_local_image_paths(
        [row],
        image_root=tmp_path / "images",
        archive_url="https://example.test/val.tar.gz",
    )

    expected_path = str(tmp_path / "images" / "val" / "species" / "example.jpg")
    expected_uri = "https://example.test/val.tar.gz#val/species/example.jpg"
    assert bound["image_path"] == expected_path
    assert bound["image_url"] == expected_uri
    assert bound["image"]["file_name"] == "val/species/example.jpg"
    assert bound["image"]["image_path"] == expected_path
    assert bound["image"]["image_url"] == expected_uri
    assert bound["image"]["url"] == expected_uri
    assert bound["evidence_refs"]["image"]["image_path"] == expected_path
    assert bound["evidence_refs"]["image"]["image_url"] == expected_uri
    assert bound["qae_triplets"][0]["evidence_refs"]["image"]["image_path"] == expected_path
    assert bound["qae_triplets"][0]["evidence_refs"]["image"]["image_url"] == expected_uri
    assert bound["qa_units"][0]["evidence_refs"]["image"]["image_path"] == expected_path
    assert bound["qa_units"][0]["evidence_refs"]["image"]["image_url"] == expected_uri
    assert bound["provenance"]["source_uri_or_hash"] == expected_uri
    assert bound["provenance"]["image_source"]["url"] == expected_uri
    assert bound["provenance"]["evidence_refs"]["image"] == {
        "image_path": expected_path,
        "image_url": expected_uri,
    }
    assert row == original


def test_bind_local_image_paths_rebinds_train_mini_schema_without_mutation(tmp_path):
    module = _prepare_module()
    old_path = "old/train-mini.jpg"
    old_uri = "old://train-mini-image"
    row = {
        "image": {
            "file_name": "train_mini/species/example.jpg",
            "image_path": old_path,
            "image_url": old_uri,
            "url": old_uri,
        },
        "image_path": old_path,
        "image_url": old_uri,
        "evidence_refs": {
            "image": {"image_path": old_path, "image_url": old_uri}
        },
        "qae_triplets": [
            {
                "evidence_refs": {
                    "image": {"image_path": old_path, "image_url": old_uri}
                }
            }
        ],
        "qa_units": [
            {
                "evidence_refs": {
                    "image": {"image_path": old_path, "image_url": old_uri}
                }
            }
        ],
        "provenance": {
            "source_uri_or_hash": old_uri,
            "image_source": {"url": old_uri},
            "evidence_refs": {
                "image": {
                    "image_path": "old/provenance/train-mini.jpg",
                    "image_url": "old://provenance-train-mini-image",
                }
            },
        },
    }
    original = copy.deepcopy(row)

    [bound] = module.bind_local_image_paths(
        [row],
        image_root=tmp_path / "train-images",
        archive_url="https://example.test/train_mini.tar.gz",
    )

    expected_path = str(
        tmp_path / "train-images" / "train_mini" / "species" / "example.jpg"
    )
    expected_uri = (
        "https://example.test/train_mini.tar.gz#train_mini/species/example.jpg"
    )
    assert bound["image_path"] == expected_path
    assert bound["image_url"] == expected_uri
    assert bound["image"] == {
        "file_name": "train_mini/species/example.jpg",
        "image_path": expected_path,
        "image_url": expected_uri,
        "url": expected_uri,
    }
    assert bound["evidence_refs"]["image"] == {
        "image_path": expected_path,
        "image_url": expected_uri,
    }
    assert bound["qae_triplets"][0]["evidence_refs"]["image"] == {
        "image_path": expected_path,
        "image_url": expected_uri,
    }
    assert bound["qa_units"][0]["evidence_refs"]["image"] == {
        "image_path": expected_path,
        "image_url": expected_uri,
    }
    assert bound["provenance"]["source_uri_or_hash"] == expected_uri
    assert bound["provenance"]["image_source"]["url"] == expected_uri
    assert bound["provenance"]["evidence_refs"]["image"] == {
        "image_path": expected_path,
        "image_url": expected_uri,
    }
    assert row == original


def test_bound_image_validation_fails_closed_for_file_and_manifest(tmp_path):
    prepare = _prepare_module()
    quality = _quality_module()
    row = _qa_row(17, "P225", "Ameiurus nebulosus")
    row.update(
        {
            "program_answer": "Ameiurus nebulosus",
            "route_verified": True,
            "audit_status": "auto_pass",
            "difficulty": {"property_route": ["P225"]},
            "quality_scores": {
                "generation_success": 1.0,
                "route_verified": 1.0,
                "answer_unique": 1.0,
                "hard_negative_count": 3,
            },
            "evidence_refs": {
                "kg_path": [{"property": {"id": "P225"}}],
                "kg_property_route": ["P225"],
            },
        }
    )
    [bound] = prepare.bind_local_image_paths(
        [row],
        image_root=tmp_path / "images",
        archive_url="https://example.test/val.tar.gz",
    )
    image_path = Path(bound["image_path"])
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"non-empty-image")
    matching_manifest = {
        bound["question_id"]: {
            "question_id": bound["question_id"],
            "image_path": bound["image_path"],
        }
    }

    issues = quality.validate_row(bound, matching_manifest)
    assert "image_file_missing" not in issues
    assert "manifest_row_missing" not in issues
    assert "manifest_image_path_mismatch" not in issues

    image_path.unlink()
    assert "image_file_missing" in quality.validate_row(bound, matching_manifest)
    assert "manifest_row_missing" in quality.validate_row(bound, {})


def test_extract_selected_images_from_tar_stream_writes_only_requested_members(tmp_path):
    module = _prepare_module()
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        _add_tar_member(archive, "val/species/keep.jpg", b"keep-bytes")
        _add_tar_member(archive, "val/species/skip.jpg", b"skip-bytes")
    archive_bytes.seek(0)

    report = module.extract_selected_images_from_tar_stream(
        archive_fileobj=archive_bytes,
        target_file_names={"val/species/keep.jpg", "val/species/missing.jpg"},
        image_root=tmp_path / "images",
    )

    assert report.requested == 2
    assert report.extracted == 1
    assert report.missing == ["val/species/missing.jpg"]
    assert (tmp_path / "images" / "val" / "species" / "keep.jpg").read_bytes() == b"keep-bytes"
    assert not (tmp_path / "images" / "val" / "species" / "skip.jpg").exists()


def test_write_reasonvqa_exports_uses_bound_image_paths(tmp_path):
    module = _prepare_module()
    rows = module.bind_local_image_paths(
        [
            {
                "question_id": 7,
                "question": "What is the scientific name of the species shown in the image?",
                "image_id": "image-7",
                "image_name": "example.jpg",
                "image": {"file_name": "val/species/example.jpg"},
                "image_path": "old/path.jpg",
                "image_url": "val/species/example.jpg",
                "source": "inaturalist_2021_val",
                "answers": ["Ameiurus nebulosus", "Puma concolor", "Corvus albus", "Acer rubrum"],
                "correct": [1, 0, 0, 0],
                "categories": [8],
                "hop": 1,
                "property_id": "P225",
                "property_label": "taxon name",
                "entity_id": "Q1",
                "entity_name": "Brown Bullhead",
                "route": ["Brown Bullhead"],
                "has_scene_graph": False,
            }
        ],
        image_root=tmp_path / "export" / "images",
        archive_url="https://example.test/val.tar.gz",
    )

    module.write_bound_reasonvqa_exports(
        rows=rows,
        export_dir=tmp_path / "export",
        split="train",
    )

    train_text = (tmp_path / "export" / "train.jsonl").read_text(encoding="utf-8")
    manifest_text = (tmp_path / "export" / "image_manifest.jsonl").read_text(
        encoding="utf-8"
    )
    assert str(tmp_path / "export" / "images" / "val" / "species" / "example.jpg") in train_text
    assert "https://example.test/val.tar.gz#val/species/example.jpg" in manifest_text


def test_filter_answer_prior_shortcuts_drops_skewed_property_groups():
    module = _prepare_module()
    rows = [
        {"property_id": "P141", "program_answer": "least concern"},
        {"property_id": "P141", "program_answer": "Least Concern"},
        {"property_id": "P141", "program_answer": "least concern"},
        {"property_id": "P141", "program_answer": "near threatened"},
        {"property_id": "P225", "program_answer": "Ameiurus nebulosus"},
        {"property_id": "P225", "program_answer": "Ptilotula penicillata"},
        {"property_id": "P225", "program_answer": "Ranunculus californicus"},
        {"property_id": "P225", "program_answer": "Corvus albus"},
    ]

    filtered, report = module.filter_answer_prior_shortcuts(
        rows,
        group_fields=("property_id",),
        max_majority_fraction=0.5,
        min_group_size=4,
    )

    assert [row["property_id"] for row in filtered] == ["P225", "P225", "P225", "P225"]
    assert report["dropped_groups"] == [
        {
            "group": {"property_id": "P141"},
            "majority_answer": "least concern",
            "majority_fraction": 0.75,
            "rows_dropped": 4,
            "total_rows": 4,
        }
    ]


def test_default_recipe_config_uses_wikidata_taxonomy_hard_negatives(tmp_path):
    module = _prepare_module()

    config = module.default_recipe_config(tmp_path / "export")

    assert config["difficulty_policy"] == {
        "negative_strategy": "wikidata_taxonomy_neighbors",
        "max_taxonomy_distance": "family",
        "drop_rows_without_hard_negatives": True,
    }


def test_default_recipe_config_uses_requested_inaturalist_source_split(tmp_path):
    module = _prepare_module()

    config = module.default_recipe_config(
        tmp_path / "export",
        source_split="train_mini",
        output_split="train",
    )

    assert config["image_source"] == "inaturalist_2021_train_mini"
    assert config["split"] == "train"
    assert set(config["category_ids_by_property"]) == set(
        module.DEFAULT_CATEGORY_IDS_BY_PROPERTY
    )


def test_generate_reasonvqa_rows_materializes_requested_source_and_binds_rows(
    monkeypatch,
    tmp_path,
):
    module = _prepare_module()
    captured = {}
    generated_rows = [{"question_id": 1, "hop": 2}]

    def fake_materialize_reasonvqa_source(**kwargs):
        captured.update(kwargs)
        rows = kwargs["row_binder"](generated_rows)
        return SimpleNamespace(rows=rows)

    monkeypatch.setattr(
        module,
        "materialize_reasonvqa_source",
        fake_materialize_reasonvqa_source,
    )

    result = module.generate_reasonvqa_rows(
        path_records=[{"path": []}],
        export_dir=tmp_path / "export",
        split="train",
        source_split="train_mini",
        image_archive_uri="https://example.test/train_mini.tar.gz",
        row_binder=lambda rows: [{**row, "bound": True} for row in rows],
    )

    source = captured["source"]
    assert source.source_id == "inaturalist_2021_train_mini"
    assert source.output_split == "train"
    assert source.image_archive_uri == "https://example.test/train_mini.tar.gz"
    assert source.image_dir == tmp_path / "export" / "images"
    assert captured["path_records"] == [{"path": []}]
    assert result == [{"question_id": 1, "hop": 2, "bound": True}]


def test_main_binds_in_materialization_before_filter_and_export(
    monkeypatch,
    tmp_path,
    capsys,
):
    module = _prepare_module()
    output_dir = tmp_path / "export"
    events = []
    rows = [_qa_row(1, "P225", "Ameiurus nebulosus")]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_inaturalist_reasonvqa_eval.py",
            "--kg-paths",
            str(tmp_path / "paths.jsonl"),
            "--output-dir",
            str(output_dir),
        ],
    )
    monkeypatch.setattr(module, "read_jsonl", lambda _path: [{"path": []}])

    def fake_generate_reasonvqa_rows(**kwargs):
        events.append("generate")
        assert kwargs["image_archive_uri"].endswith("/2021/val.tar.gz")
        bound_rows = kwargs["row_binder"](rows)
        events.append("bind")
        return bound_rows

    def fake_filter_answer_prior_shortcuts(filtered_rows, **_kwargs):
        events.append("filter")
        return filtered_rows, {"dropped_rows": 0}

    def fake_write_bound_reasonvqa_exports(**_kwargs):
        events.append("export")

    def fake_ensure_images_available(**_kwargs):
        events.append("image_prepare")
        return module.ImageAvailabilityReport(
            requested=1,
            already_present=1,
            extracted=0,
            missing=[],
            invalid=[],
            scanned_members=0,
            image_bytes=10,
        )

    monkeypatch.setattr(module, "generate_reasonvqa_rows", fake_generate_reasonvqa_rows)
    monkeypatch.setattr(
        module,
        "filter_answer_prior_shortcuts",
        fake_filter_answer_prior_shortcuts,
    )
    monkeypatch.setattr(
        module,
        "write_bound_reasonvqa_exports",
        fake_write_bound_reasonvqa_exports,
    )
    monkeypatch.setattr(
        module,
        "ensure_images_available",
        fake_ensure_images_available,
    )

    assert module.main() == 0

    capsys.readouterr()
    assert events == ["generate", "bind", "filter", "image_prepare", "export"]


def test_default_category_map_covers_all_inaturalist_final_properties():
    module = _prepare_module()
    templates = _template_module()

    assert set(module.DEFAULT_CATEGORY_IDS_BY_PROPERTY) == set(
        templates.INATURALIST_QA_PROPERTY_IDS
    )


def test_main_derives_train_mini_archive_and_source_split(
    monkeypatch,
    tmp_path,
    capsys,
):
    module = _prepare_module()
    output_dir = tmp_path / "export"
    captured_kwargs = {}
    rows = [
        _qa_row(
            question_id=1,
            property_id="P225",
            answer="Ameiurus nebulosus",
            image_prefix="train_mini",
            source="inaturalist_2021_train_mini",
        )
    ]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_inaturalist_reasonvqa_eval.py",
            "--kg-paths",
            str(tmp_path / "paths.jsonl"),
            "--output-dir",
            str(output_dir),
            "--inaturalist-split",
            "train_mini",
            "--output-split",
            "train",
            "--no-download-images",
        ],
    )
    monkeypatch.setattr(module, "read_jsonl", lambda _path: [{"path": []}])

    def fake_generate_reasonvqa_rows(**kwargs):
        captured_kwargs.update(kwargs)
        return kwargs["row_binder"](rows)

    monkeypatch.setattr(module, "generate_reasonvqa_rows", fake_generate_reasonvqa_rows)

    assert module.main() == 0

    summary = json.loads(capsys.readouterr().out)
    assert captured_kwargs["source_split"] == "train_mini"
    assert captured_kwargs["split"] == "train"
    assert summary["source_split"] == "train_mini"
    assert summary["split"] == "train"
    assert summary["archive_url"].endswith("/2021/train_mini.tar.gz")
    manifest_text = (output_dir / "image_manifest.jsonl").read_text(encoding="utf-8")
    assert "train_mini.tar.gz#train_mini/species/example-1.jpg" in manifest_text


def test_attach_neighbor_candidates_matches_root_property_and_route():
    module = _prepare_module()
    path_records = [
        {
            "root": {"qid": "Q1", "label": "California buttercup"},
            "route_properties": ["P225"],
        },
        {
            "root": {"qid": "Q1", "label": "California buttercup"},
            "route_properties": ["P1843"],
        },
    ]
    cache_rows = [
        {
            "root_qid": "Q1",
            "property_id": "P225",
            "route_properties": ["P225"],
            "candidates": [
                {"label": "Ranunculus repens", "relation": "same_genus"},
                {"label": "Ranunculus acris", "relation": "same_genus"},
            ],
        },
        {
            "root_qid": "Q2",
            "property_id": "P225",
            "route_properties": ["P225"],
            "candidates": [{"label": "Quercus rubra", "relation": "same_genus"}],
        },
    ]

    enriched, report = module.attach_neighbor_candidates_to_path_records(
        path_records,
        cache_rows,
    )

    assert enriched[0]["choice_candidates"] == [
        {"label": "Ranunculus repens", "relation": "same_genus"},
        {"label": "Ranunculus acris", "relation": "same_genus"},
    ]
    assert "choice_candidates" not in enriched[1]
    assert report == {
        "cache_rows": 2,
        "path_records_seen": 2,
        "path_records_enriched": 1,
        "candidate_count": 2,
    }


def test_main_always_applies_answer_prior_filter(monkeypatch, tmp_path, capsys):
    module = _prepare_module()
    output_dir = tmp_path / "export"
    rows = [
        _qa_row(question_id=1, property_id="P141", answer="least concern"),
        _qa_row(question_id=2, property_id="P141", answer="Least Concern"),
        _qa_row(question_id=3, property_id="P141", answer="least concern"),
        _qa_row(question_id=4, property_id="P141", answer="near threatened"),
        _qa_row(question_id=5, property_id="P225", answer="Ameiurus nebulosus"),
        _qa_row(question_id=6, property_id="P225", answer="Ptilotula penicillata"),
        _qa_row(question_id=7, property_id="P225", answer="Ranunculus californicus"),
        _qa_row(question_id=8, property_id="P225", answer="Corvus albus"),
    ]

    monkeypatch.setattr(sys, "argv", [
        "prepare_inaturalist_reasonvqa_eval.py",
        "--kg-paths",
        str(tmp_path / "paths.jsonl"),
        "--output-dir",
        str(output_dir),
        "--no-download-images",
        "--max-answer-prior-fraction",
        "0.5",
        "--min-answer-prior-group-size",
        "4",
    ])
    monkeypatch.setattr(module, "read_jsonl", lambda _path: [{"path": []}])
    monkeypatch.setattr(module, "generate_reasonvqa_rows", lambda **_kwargs: rows)

    assert module.main() == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["qa_rows"] == 4
    assert summary["answer_prior_filter"]["dropped_rows"] == 4
    merged_rows = [
        json.loads(line)
        for line in (output_dir / "knowledge_reasoning_vqa_merged.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {row["property_id"] for row in merged_rows} == {"P225"}


def test_cli_rejects_answer_prior_shortcut_escape_hatch(monkeypatch):
    module = _prepare_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_inaturalist_reasonvqa_eval.py",
            "--allow-answer-prior-shortcuts",
        ],
    )

    with pytest.raises(SystemExit):
        module.parse_args()


def test_cli_rejects_model_confusion_distractor_injection(monkeypatch):
    module = _prepare_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_inaturalist_reasonvqa_eval.py",
            "--confusion-predictions",
            "predictions.jsonl",
        ],
    )

    with pytest.raises(SystemExit):
        module.parse_args()


def _add_tar_member(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    archive.addfile(info, io.BytesIO(content))


def _qa_row(
    question_id: int,
    property_id: str,
    answer: str,
    *,
    image_prefix: str = "val",
    source: str = "inaturalist_2021_val",
) -> dict[str, object]:
    return {
        "question_id": question_id,
        "question": "What is the answer?",
        "image_id": f"image-{question_id}",
        "image_name": f"example-{question_id}.jpg",
        "image": {"file_name": f"{image_prefix}/species/example-{question_id}.jpg"},
        "image_path": "",
        "image_url": f"{image_prefix}/species/example-{question_id}.jpg",
        "source": source,
        "answers": [answer, "choice-b", "choice-c", "choice-d"],
        "correct": [1, 0, 0, 0],
        "program_answer": answer,
        "categories": [8],
        "hop": 1,
        "property_id": property_id,
        "property_label": "property",
        "entity_id": "Q1",
        "entity_name": "Example species",
        "route": [property_id],
        "has_scene_graph": False,
    }

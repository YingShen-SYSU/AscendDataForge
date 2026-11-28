import sys
import copy
import unittest
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_backends.adapter import BackendAdapter
from model_backends.registry import BACKENDS, get_backend
from run_pipeline import load_config
from core_frames_common import prompt_text


class BackendContracts(unittest.TestCase):
    def test_every_registered_backend_has_valid_contract(self):
        for name in BACKENDS:
            with self.subTest(name=name):
                backend = get_backend(name)
                self.assertIsInstance(backend, BackendAdapter)
                self.assertEqual(backend.name, name)

    def test_incomplete_backend_is_rejected(self):
        module = ModuleType("incomplete")
        with self.assertRaisesRegex(TypeError, "build_train_commands"):
            BackendAdapter.from_module("incomplete", module)

    def test_unknown_backend_is_actionable(self):
        with self.assertRaisesRegex(ValueError, "implemented backends"):
            get_backend("does_not_exist")

    def test_qwen32_existing_config_expands(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = load_config(config_path)
        config["evaluation"].pop("metrics", None)
        backend = get_backend(config["model"]["backend"])
        train = backend.build_train_commands(config, ROOT, config_path, True)
        evaluate = backend.build_evaluate_commands(config, ROOT, config_path, True)
        self.assertEqual(len(train), 3)
        self.assertEqual(len(evaluate), 3)
        self.assertTrue(all(command[-1] == "--dry-run" for command in train + evaluate))

    def test_metrics_disabled_preserves_inference_only_graph(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = load_config(config_path)
        config["evaluation"].pop("metrics", None)
        backend = get_backend(config["model"]["backend"])
        commands = backend.build_evaluate_commands(config, ROOT, config_path, True)
        self.assertEqual(len(commands), 3)

    def test_structural_validation_graph_covers_each_enabled_route(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = copy.deepcopy(load_config(config_path))
        config["evaluation"]["metrics"] = {
            "structural_validation": True,
        }
        backend = get_backend(config["model"]["backend"])
        commands = backend.build_evaluate_commands(config, ROOT, config_path, True)
        self.assertEqual(len(commands), 5)
        rendered = [" ".join(command) for command in commands]
        self.assertEqual(sum("validate_prediction_set.py" in item for item in rendered), 2)

    def test_semantic_graph_runs_exactly_once(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = copy.deepcopy(load_config(config_path))
        config["evaluation"]["expected_rows"] = 500
        config["evaluation"]["metrics"] = {
            "structural_validation": True,
            "semantic": {
                "enabled": True,
                "protocol": "videoespresso_multimodal_api_semantic_v1",
                "threshold": 80,
                "repeats": 1,
                "api": {
                    "base_url": "https://api.example.com/v1",
                    "api_key_env": "VIDEOESPRESSO_JUDGE_API_KEY",
                    "model": "multimodal-model",
                },
                "arms": ["base", "route_a"],
            },
        }
        backend = get_backend(config["model"]["backend"])
        commands = backend.build_evaluate_commands(config, ROOT, config_path, True)
        rendered = [" ".join(command) for command in commands]
        self.assertEqual(sum("judge_videoespresso_semantic_api.py" in item for item in rendered), 1)
        self.assertEqual(sum("validate_semantic_api_independent.py" in item for item in rendered), 1)
        self.assertFalse(any("aggregate_semantic_repeats.py" in item for item in rendered))
        self.assertTrue(all(command[-1] == "--dry-run" for command in commands))

    def test_semantic_graph_rejects_multiple_runs(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = copy.deepcopy(load_config(config_path))
        config["evaluation"]["metrics"] = {
            "semantic": {
                "enabled": True,
                "protocol": "videoespresso_multimodal_api_semantic_v1",
                "threshold": 80,
                "repeats": 3,
                "api": {
                    "base_url": "https://api.example.com/v1",
                    "api_key_env": "VIDEOESPRESSO_JUDGE_API_KEY",
                    "model": "multimodal-model",
                },
            }
        }
        backend = get_backend(config["model"]["backend"])
        with self.assertRaisesRegex(ValueError, "exactly one run"):
            backend.build_evaluate_commands(config, ROOT, config_path, True)

    def test_semantic_graph_rejects_implicit_protocol(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = copy.deepcopy(load_config(config_path))
        config["evaluation"]["metrics"] = {
            "semantic": {"enabled": True}
        }
        backend = get_backend(config["model"]["backend"])
        with self.assertRaisesRegex(ValueError, "missing explicit fields"):
            backend.build_evaluate_commands(config, ROOT, config_path, True)

    def test_semantic_graph_rejects_blank_user_api_information(self):
        config_path = ROOT / "configs" / "qwen_multidevice_route_a.yaml"
        config = copy.deepcopy(load_config(config_path))
        config["evaluation"]["metrics"] = {
            "semantic": {
                "enabled": True,
                "protocol": "videoespresso_multimodal_api_semantic_v1",
                "threshold": 80,
                "api": {"base_url": "", "api_key_env": "", "model": ""},
            }
        }
        backend = get_backend(config["model"]["backend"])
        with self.assertRaisesRegex(ValueError, "must be filled by the user"):
            backend.build_evaluate_commands(config, ROOT, config_path, True)

    def test_public_pipeline_has_no_retired_judge_naming(self):
        paths = [ROOT / "pipelines", ROOT / "tests", ROOT / "configs", ROOT / "README.md"]
        text = ""
        for path in paths:
            if path.is_dir():
                text += "\n".join(
                    item.read_text(encoding="utf-8")
                    for pattern in ("*.py", "*.yaml")
                    for item in path.rglob(pattern)
                )
            else:
                text += path.read_text(encoding="utf-8")
        retired_product_name = "co" + "dex"
        self.assertNotIn("semantic_" + retired_product_name, text.lower())
        self.assertNotIn("validate_" + retired_product_name, text.lower())

    def test_pipeline_sources_do_not_name_backends(self):
        pipeline_text = "\n".join(
            path.read_text(encoding="utf-8") for path in (ROOT / "pipelines").glob("*.py")
        )
        for backend_name in BACKENDS:
            self.assertNotIn(backend_name, pipeline_text)

    def test_generated_evidence_default_is_size_neutral(self):
        for name in ("qwen2_5_vl", "qwen2_5_vl_32b", "minicpm_v2_6"):
            with self.subTest(name=name):
                module = get_backend(name).module
                config = {
                    "output": {"experiment_root": "/experiments/arbitrary-dataset"}
                }
                self.assertEqual(
                    module._paths(config)["train_evidence"],
                    "/experiments/arbitrary-dataset/route_a/generated_evidence_train.jsonl",
                )

    def test_media_validator_has_no_fixed_size_allow_list(self):
        source = (ROOT / "validate_route_a_media.py").read_text(encoding="utf-8")
        self.assertNotIn("known_contracts", source)
        self.assertNotIn("(1000, 2948)", source)

    def test_shared_prompt_contract(self):
        row = {"question": "What happens?"}
        self.assertEqual(
            prompt_text(row, "evidence"),
            "What happens?\nPlease provide evidence to help answer the question.",
        )
        self.assertEqual(
            prompt_text(row, "direct_answer"),
            "What happens?\nPlease answer the question.",
        )
        ordinary = prompt_text(row, "answer", "A person opens the door.")
        strict = prompt_text(row, "answer", "A person opens the door.", strict_stage2=True)
        self.assertTrue(strict.startswith(ordinary + "\n\nInstructions:"))
        self.assertIn("Do not add unstated actions", strict)

    def test_qwen_family_paths_preserve_size_specific_device_routes(self):
        config = {"output": {"experiment_root": "/experiments/example"}}
        qwen7 = get_backend("qwen2_5_vl").module._paths(config)
        qwen32 = get_backend("qwen2_5_vl_32b").module._paths(config)
        self.assertEqual(qwen7["stage1"], "/experiments/example/route_a/qwen-stage1")
        self.assertEqual(qwen32["stage1"], "/experiments/example/route_a/qwen32-stage1")
        self.assertEqual(qwen7["train_evidence"], qwen32["train_evidence"])


if __name__ == "__main__":
    unittest.main()

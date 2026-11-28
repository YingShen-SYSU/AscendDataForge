from .common import csv_gpus, require, require_mapping, route_artifact_paths, runtime_python


def _paths(config):
    return route_artifact_paths(config, "qwen32")


def _common_model_args(config):
    model = require_mapping(config, "model")
    training = require_mapping(config, "training")
    return [
        "--model-path", str(require(model, "base_model")),
        "--gpus", csv_gpus(require(training, "gpus")),
        "--min-pixels", str(training.get("min_pixels", 100352)),
        "--max-pixels", str(training.get("max_pixels", 100352)),
        "--max-memory-per-gpu", str(training.get("max_memory_per_gpu", "21GiB")),
    ]


def build_train_stage_command(config, stage, script_dir, config_path, dry_run):
    del config_path
    if stage not in {"stage1", "stage2"}:
        raise ValueError("stage must be stage1 or stage2")
    dataset = require_mapping(config, "dataset")
    training = require_mapping(config, "training")
    paths = _paths(config)
    mode = "evidence" if stage == "stage1" else "answer"
    epochs = training.get("epochs", 1) if stage == "stage1" else training.get("stage2_epochs", 1)
    lr = training.get("stage1_lr", 1e-5) if stage == "stage1" else training.get("stage2_lr", 1e-5)
    command = [
        runtime_python(config), str(script_dir / "train_qwen32_core_frames.py"),
        "--annotations", str(require(dataset, "annotations")),
        "--image-root", str(require(dataset, "image_root")),
        *_common_model_args(config),
        "--output-dir", paths[stage],
        "--stage", mode,
        "--epochs", str(epochs),
        "--gradient-accumulation", str(training.get("grad_accum", 4)),
        "--learning-rate", str(lr),
        "--lora-r", str(require(training, "lora_r")),
        "--lora-alpha", str(require(training, "lora_alpha")),
        "--lora-dropout", str(training.get("lora_dropout", 0.05)),
        "--seed", str(training.get("seed", 20260828)),
        "--disable-gradient-clipping",
        "--strict-stage2",
    ]
    if stage == "stage1":
        for epoch in training.get("checkpoint_epochs", [1, 2, 3]):
            command += ["--checkpoint-epoch", str(epoch)]
    else:
        command += ["--evidence-predictions", str(training.get("evidence_predictions", paths["train_evidence"]))]
    if dry_run:
        command.append("--dry-run")
    return command


def build_train_direct_answer_command(config, script_dir, config_path, dry_run):
    del config_path
    dataset = require_mapping(config, "dataset")
    training = require_mapping(config, "training")
    paths = _paths(config)
    command = [
        runtime_python(config), str(script_dir / "train_qwen32_core_frames.py"),
        "--annotations", str(require(dataset, "annotations")),
        "--image-root", str(require(dataset, "image_root")),
        *_common_model_args(config),
        "--output-dir", paths["direct_answer"],
        "--stage", "direct_answer",
        "--epochs", str(training.get("direct_answer_epochs", training.get("epochs", 1))),
        "--gradient-accumulation", str(training.get("grad_accum", 4)),
        "--learning-rate", str(training.get("direct_answer_lr", training.get("learning_rate", 1e-5))),
        "--lora-r", str(require(training, "lora_r")),
        "--lora-alpha", str(require(training, "lora_alpha")),
        "--lora-dropout", str(training.get("lora_dropout", 0.05)),
        "--seed", str(training.get("seed", 20260831)),
        "--disable-gradient-clipping",
    ]
    for epoch in training.get("direct_answer_checkpoint_epochs", []):
        command += ["--checkpoint-epoch", str(epoch)]
    if training.get("direct_answer_max_updates") is not None:
        command += ["--max-updates", str(training["direct_answer_max_updates"])]
    if dry_run:
        command.append("--dry-run")
    return command


def build_train_evidence_command(config, script_dir, dry_run):
    dataset = require_mapping(config, "dataset")
    training = require_mapping(config, "training")
    paths = _paths(config)
    command = [
        runtime_python(config), str(script_dir / "infer_qwen32_core_frames.py"),
        "--annotations", str(require(dataset, "annotations")),
        "--image-root", str(require(dataset, "image_root")),
        *_common_model_args(config),
        "--adapter", paths["stage1_adapter"],
        "--mode", "evidence",
        "--output", paths["train_evidence"],
        "--max-new-tokens", str(training.get("evidence_max_new_tokens", 256)),
        "--strict-stage2",
    ]
    if dry_run:
        command.append("--dry-run")
    return command


def build_evaluate_commands(config, script_dir, dry_run):
    evaluation = require_mapping(config, "evaluation")
    training = require_mapping(config, "training")
    paths = _paths(config)
    name = str(evaluation.get("name", "official500"))
    root = f"{paths['root']}/evaluation/{name}"
    common = [
        "--annotations", str(require(evaluation, "annotations")),
        "--image-root", str(require(evaluation, "image_root")),
        *_common_model_args(config),
        "--strict-stage2",
    ]
    commands = []
    if evaluation.get("run_base", True):
        commands.append([
            runtime_python(config), str(script_dir / "infer_qwen32_core_frames.py"),
            *common, "--mode", "direct_answer",
            "--output", f"{root}/base_predictions.jsonl",
            "--max-new-tokens", str(evaluation.get("answer_max_new_tokens", 128)),
        ])
    if evaluation.get("run_route_a", True):
        evidence = f"{root}/route_a_evidence.jsonl"
        commands.append([
            runtime_python(config), str(script_dir / "infer_qwen32_core_frames.py"),
            *common, "--adapter", str(evaluation.get("route_a_stage1", paths["stage1_adapter"])),
            "--mode", "evidence", "--output", evidence,
            "--max-new-tokens", str(evaluation.get("evidence_max_new_tokens", 256)),
        ])
        commands.append([
            runtime_python(config), str(script_dir / "infer_qwen32_core_frames.py"),
            *common, "--adapter", str(evaluation.get("route_a_stage2", paths["stage2_adapter"])),
            "--mode", "answer", "--evidence-predictions", evidence,
            "--output", f"{root}/route_a_predictions.jsonl",
            "--max-new-tokens", str(evaluation.get("answer_max_new_tokens", 128)),
        ])
    if evaluation.get("run_direct_answer_sft", False):
        commands.append([
            runtime_python(config), str(script_dir / "infer_qwen32_core_frames.py"),
            *common,
            "--adapter", str(evaluation.get("direct_answer_adapter", paths["direct_answer_adapter"])),
            "--mode", "direct_answer",
            "--output", f"{root}/direct_answer_sft_predictions.jsonl",
            "--max-new-tokens", str(evaluation.get("answer_max_new_tokens", 128)),
        ])
    if not commands:
        raise ValueError("evaluation must enable run_base, run_route_a, or run_direct_answer_sft")
    if dry_run:
        for command in commands:
            command.append("--dry-run")
    return commands

from .common import backend_options, csv_gpus, require, require_mapping, runtime_python


def _paths(config):
    root = str(require(require_mapping(config, "output"), "experiment_root")).rstrip("/")
    return {
        "root": root,
        "stage1": f"{root}/route_a/minicpm-stage1",
        "stage1_adapter": f"{root}/route_a/minicpm-stage1/adapter",
        "train_evidence": f"{root}/route_a/generated_evidence_train.jsonl",
        "stage2": f"{root}/route_a/minicpm-stage2",
        "stage2_adapter": f"{root}/route_a/minicpm-stage2/adapter",
        "direct_answer": f"{root}/direct_answer/minicpm-answer-sft",
        "direct_answer_adapter": f"{root}/direct_answer/minicpm-answer-sft/adapter",
    }


def _model_args(config):
    options = backend_options(config)
    return [
        "--max-slice-nums",
        str(options.get("max_slice_nums", 1)),
        "--max-input-length",
        str(options.get("max_input_length", 6144)),
    ]


def build_train_stage_command(config, stage, script_dir, config_path, dry_run):
    del config_path
    dataset = require_mapping(config, "dataset")
    model = require_mapping(config, "model")
    training = require_mapping(config, "training")
    paths = _paths(config)
    smoke = training.get("smoke")
    if stage not in {"stage1", "stage2"}:
        raise ValueError("stage must be stage1 or stage2")
    mode = "evidence" if stage == "stage1" else "answer"
    output = paths[stage]
    if smoke is not None:
        output = f"{paths['root']}/{stage}-smoke{require(smoke, 'max_updates')}"
    command = [
        runtime_python(config),
        str(script_dir / "train_minicpm_core_frames.py"),
        "--annotations",
        str(require(dataset, "annotations")),
        "--image-root",
        str(require(dataset, "image_root")),
        "--model-path",
        str(require(model, "base_model")),
        "--output-dir",
        output,
        "--stage",
        mode,
        "--epochs",
        str(training.get("epochs", 1)),
        "--gradient-accumulation",
        str(training.get("grad_accum", 1)),
        "--learning-rate",
        str(
            training.get(
                "stage1_lr" if stage == "stage1" else "stage2_lr",
                training.get("learning_rate", 2e-5),
            )
        ),
        "--lora-r",
        str(require(training, "lora_r")),
        "--lora-alpha",
        str(require(training, "lora_alpha")),
        "--lora-dropout",
        str(training.get("lora_dropout", 0.05)),
        "--seed",
        str(training.get("seed", 20260823)),
        "--gpu",
        str(require(training, "gpus")[0]),
        "--optimizer-device",
        str(training.get("optimizer_device", "cpu")),
        *_model_args(config),
    ]
    if stage == "stage2":
        command += [
            "--evidence-predictions",
            str(training.get("evidence_predictions", paths["train_evidence"])),
        ]
    if smoke is not None:
        command += ["--max-updates", str(require(smoke, "max_updates"))]
    max_grad_norm = training.get("max_grad_norm", 1.0)
    if max_grad_norm is None:
        command.append("--disable-gradient-clipping")
    else:
        command += ["--max-grad-norm", str(max_grad_norm)]
    if dry_run:
        command.append("--dry-run")
    return command


def build_train_evidence_command(config, script_dir, dry_run):
    dataset = require_mapping(config, "dataset")
    model = require_mapping(config, "model")
    training = require_mapping(config, "training")
    paths = _paths(config)
    command = [
        runtime_python(config),
        str(script_dir / "infer_minicpm_core_frames.py"),
        "--annotations",
        str(require(dataset, "annotations")),
        "--image-root",
        str(require(dataset, "image_root")),
        "--model-path",
        str(require(model, "base_model")),
        "--adapter",
        paths["stage1_adapter"],
        "--mode",
        "evidence",
        "--output",
        paths["train_evidence"],
        "--gpus",
        csv_gpus(training.get("generation_gpus", training.get("gpus"))),
        "--max-new-tokens",
        str(training.get("evidence_max_new_tokens", 256)),
        *_model_args(config),
    ]
    if dry_run:
        command.append("--dry-run")
    return command


def build_train_direct_answer_command(config, script_dir, config_path, dry_run):
    del config_path
    dataset = require_mapping(config, "dataset")
    model = require_mapping(config, "model")
    training = require_mapping(config, "training")
    paths = _paths(config)
    command = [
        runtime_python(config), str(script_dir / "train_minicpm_core_frames.py"),
        "--annotations", str(require(dataset, "annotations")),
        "--image-root", str(require(dataset, "image_root")),
        "--model-path", str(require(model, "base_model")),
        "--output-dir", paths["direct_answer"],
        "--stage", "direct_answer",
        "--epochs", str(training.get("direct_answer_epochs", training.get("epochs", 1))),
        "--gradient-accumulation", str(training.get("grad_accum", 1)),
        "--learning-rate", str(training.get("direct_answer_lr", training.get("learning_rate", 1e-5))),
        "--lora-r", str(require(training, "lora_r")),
        "--lora-alpha", str(require(training, "lora_alpha")),
        "--lora-dropout", str(training.get("lora_dropout", 0.05)),
        "--seed", str(training.get("seed", 20260831)),
        "--gpu", str(require(training, "gpus")[0]),
        "--optimizer-device", str(training.get("optimizer_device", "cpu")),
        *_model_args(config),
    ]
    if training.get("direct_answer_max_updates") is not None:
        command += ["--max-updates", str(training["direct_answer_max_updates"])]
    max_grad_norm = training.get("max_grad_norm", 1.0)
    if max_grad_norm is None:
        command.append("--disable-gradient-clipping")
    else:
        command += ["--max-grad-norm", str(max_grad_norm)]
    if dry_run:
        command.append("--dry-run")
    return command


def build_evaluate_commands(config, script_dir, dry_run):
    evaluation = require_mapping(config, "evaluation")
    model = require_mapping(config, "model")
    training = require_mapping(config, "training")
    paths = _paths(config)
    name = str(evaluation.get("name", "official500"))
    root = f"{paths['root']}/evaluation/{name}"
    gpus = csv_gpus(
        evaluation.get(
            "gpus", training.get("generation_gpus", training.get("gpus"))
        )
    )
    stage1_adapter = str(
        evaluation.get("route_a_stage1", paths["stage1_adapter"])
    )
    stage2_adapter = str(
        evaluation.get("route_a_stage2", paths["stage2_adapter"])
    )
    common = [
        "--annotations",
        str(require(evaluation, "annotations")),
        "--image-root",
        str(require(evaluation, "image_root")),
        "--model-path",
        str(require(model, "base_model")),
        "--gpus",
        gpus,
        *_model_args(config),
    ]
    commands = []
    if evaluation.get("run_base", True):
        commands.append(
            [
                runtime_python(config),
                str(script_dir / "infer_minicpm_core_frames.py"),
                *common,
                "--mode",
                "direct_answer",
                "--output",
                f"{root}/base_predictions.jsonl",
                "--max-new-tokens",
                str(evaluation.get("answer_max_new_tokens", 128)),
            ]
        )
    if evaluation.get("run_route_a", True):
        evidence = f"{root}/route_a_evidence.jsonl"
        commands.append(
            [
                runtime_python(config),
                str(script_dir / "infer_minicpm_core_frames.py"),
                *common,
                "--adapter",
                stage1_adapter,
                "--mode",
                "evidence",
                "--output",
                evidence,
                "--max-new-tokens",
                str(evaluation.get("evidence_max_new_tokens", 256)),
            ]
        )
        commands.append(
            [
                runtime_python(config),
                str(script_dir / "infer_minicpm_core_frames.py"),
                *common,
                "--adapter",
                stage2_adapter,
                "--mode",
                "answer",
                "--evidence-predictions",
                evidence,
                "--output",
                f"{root}/route_a_predictions.jsonl",
                "--max-new-tokens",
                str(evaluation.get("answer_max_new_tokens", 128)),
            ]
        )
    if evaluation.get("run_direct_answer_sft", False):
        commands.append(
            [
                runtime_python(config),
                str(script_dir / "infer_minicpm_core_frames.py"),
                *common,
                "--adapter",
                str(evaluation.get("direct_answer_adapter", paths["direct_answer_adapter"])),
                "--mode",
                "direct_answer",
                "--output",
                f"{root}/direct_answer_sft_predictions.jsonl",
                "--max-new-tokens",
                str(evaluation.get("answer_max_new_tokens", 128)),
            ]
        )
    if not commands:
        raise ValueError(
            "evaluation must enable run_base, run_route_a, or run_direct_answer_sft"
        )
    if dry_run:
        for command in commands:
            command.append("--dry-run")
    return commands

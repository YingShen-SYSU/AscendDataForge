"""LLaVA-Qwen compatibility operations behind the public backend contract."""

from .common import csv_gpus, require, require_mapping, runtime_python


def build_train_commands(config, script_dir, config_path, dry_run):
    del config_path
    dataset = require_mapping(config, "dataset")
    model = require_mapping(config, "model")
    output = require_mapping(config, "output")
    training = require_mapping(config, "training")
    if training.get("workflow", "route_a") != "route_a":
        raise ValueError("llava_qwen supports only the route_a training workflow")
    command = [
        "bash", str(script_dir / "run_route_a_training.sh"),
        "--experiment-root", str(require(output, "experiment_root")),
        "--annotations", str(require(dataset, "annotations")),
        "--frame-root", str(require(dataset, "image_root")),
        "--llava-repo", str(require(model, "llava_repo")),
        "--base-model", str(require(model, "base_model")),
        "--vision-tower", str(require(model, "vision_tower")),
        "--gpus", csv_gpus(require(training, "gpus")),
        "--epochs", str(require(training, "epochs")),
        "--stage1-lr", str(require(training, "stage1_lr")),
        "--stage2-lr", str(require(training, "stage2_lr")),
        "--lora-r", str(require(training, "lora_r")),
        "--lora-alpha", str(require(training, "lora_alpha")),
        "--grad-accum", str(require(training, "grad_accum")),
        "--model-max-length", str(require(training, "model_max_length")),
        "--python", runtime_python(config),
    ]
    if "lora_dropout" in training:
        command += ["--lora-dropout", str(training["lora_dropout"])]
    if dry_run:
        command.append("--dry-run")
    return [command]


def build_evaluate_commands(config, script_dir, dry_run):
    evaluation = require_mapping(config, "evaluation")
    model = require_mapping(config, "model")
    output = require_mapping(config, "output")
    training = require_mapping(config, "training")
    root = str(require(output, "experiment_root")).rstrip("/")
    command = [
        "bash", str(script_dir / "run_frozen_eval.sh"),
        "--experiment-root", root,
        "--annotations", str(require(evaluation, "annotations")),
        "--image-root", str(require(evaluation, "image_root")),
        "--base-model", str(require(model, "base_model")),
        "--vision-tower", str(require(model, "vision_tower")),
        "--eval-name", str(evaluation.get("name", "frozen_eval")),
        "--gpus", csv_gpus(evaluation.get("gpus", training.get("gpus"))),
        "--python", runtime_python(config),
    ]
    run_base = evaluation.get("run_base", True)
    run_route = evaluation.get("run_route_a", True)
    if not run_base:
        command.append("--skip-base")
    if run_route:
        command += [
            "--route-a-stage1",
            str(evaluation.get("route_a_stage1", f"{root}/route_a/llava-lora-stage1-full")),
            "--route-a-stage2",
            str(evaluation.get("route_a_stage2", f"{root}/route_a/llava-lora-stage2-full")),
        ]
    if not run_base and not run_route:
        raise ValueError("evaluation must enable run_base or run_route_a")
    if dry_run:
        command.append("--dry-run")
    return [command]


def evaluation_outputs(config):
    evaluation = require_mapping(config, "evaluation")
    root = str(require(require_mapping(config, "output"), "experiment_root")).rstrip("/")
    root = f"{root}/evaluation/{evaluation.get('name', 'frozen_eval')}"
    outputs = {}
    if evaluation.get("run_base", True):
        outputs["base"] = f"{root}/base_direct_answer.jsonl"
    if evaluation.get("run_route_a", True):
        outputs["route_a"] = f"{root}/route_a_answer.jsonl"
    return outputs

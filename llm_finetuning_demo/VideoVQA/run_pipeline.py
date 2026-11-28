#!/usr/bin/env python3
import argparse
import shlex
import subprocess
from pathlib import Path

import yaml

from model_backends.common import require, require_mapping
from model_backends.registry import get_backend
from pipelines.frozen_eval import build_evaluate_commands
from pipelines.route_a import build_train_commands


def load_config(path):
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config root must be a mapping")
    return value


def freeze_config(config_path, config):
    output = require_mapping(config, "output")
    root = Path(str(require(output, "experiment_root")))
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "pipeline_config.yaml"
    source_bytes = Path(config_path).read_bytes()
    if destination.exists():
        if destination.read_bytes() != source_bytes:
            raise ValueError(f"refusing to replace different frozen config: {destination}")
    else:
        destination.write_bytes(source_bytes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("action", choices=("train", "evaluate", "all"))
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    model = require_mapping(config, "model")
    backend_name = str(require(model, "backend"))
    backend = get_backend(backend_name)
    script_dir = Path(__file__).resolve().parent
    if not args.dry_run and not args.print_command:
        freeze_config(config_path, config)

    actions = ("train", "evaluate") if args.action == "all" else (args.action,)
    for action in actions:
        commands = (
            build_train_commands(config, backend, script_dir, config_path, args.dry_run)
            if action == "train"
            else build_evaluate_commands(config, backend, script_dir, config_path, args.dry_run)
        )
        for index, command in enumerate(commands, 1):
            print(f"[{backend_name}:{action}:{index}] {shlex.join(command)}", flush=True)
            if not args.print_command:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--require-overfit", action="store_true")
    args = parser.parse_args()
    root = Path(args.run_dir)
    errors = []
    config_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    state_path = root / "trainer_state.json"
    if not config_path.is_file():
        errors.append("missing adapter_config.json")
    if not weights_path.is_file():
        errors.append("missing adapter_model.safetensors")
    tensor_count = 0
    if weights_path.is_file():
        with safe_open(weights_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                tensor_count += 1
                if not tensor.isfinite().all().item():
                    errors.append(f"nonfinite tensor: {key}")
    losses = []
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        losses = [float(item["loss"]) for item in state.get("log_history", []) if "loss" in item]
        if any(not math.isfinite(value) for value in losses):
            errors.append("nonfinite training loss")
    else:
        errors.append("missing trainer_state.json")
    if args.require_overfit:
        if len(losses) < 5:
            errors.append(f"insufficient loss observations: {len(losses)}")
        elif min(losses[-5:]) >= losses[0] * 0.9:
            errors.append(f"overfit loss gate failed: first={losses[0]} last5_min={min(losses[-5:])}")
    result = {
        "status": "passed" if not errors else "failed",
        "tensor_count": tensor_count,
        "loss_count": len(losses),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "min_loss": min(losses) if losses else None,
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

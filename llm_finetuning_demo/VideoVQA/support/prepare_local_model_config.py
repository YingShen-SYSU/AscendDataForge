#!/usr/bin/env python3
import argparse
import json
import os
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--vision-tower", required=True)
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    vision_tower = Path(args.vision_tower).resolve()
    config_path = model_dir / "config.json"
    backup_path = model_dir / "config.upstream.json"

    for required in (config_path, vision_tower / "config.json", vision_tower / "model.safetensors"):
        if not required.is_file():
            raise FileNotFoundError(required)

    if not backup_path.exists():
        shutil.copy2(config_path, backup_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    previous = config.get("mm_vision_tower")
    config["mm_vision_tower"] = str(vision_tower)
    temp_path = config_path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, config_path)
    print(json.dumps({"model_config": str(config_path), "previous_mm_vision_tower": previous,
                      "mm_vision_tower": str(vision_tower), "backup": str(backup_path)}))


if __name__ == "__main__":
    main()

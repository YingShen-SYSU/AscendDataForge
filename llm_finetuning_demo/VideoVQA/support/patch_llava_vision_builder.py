#!/usr/bin/env python3
import argparse
import os
import shutil
from pathlib import Path


OLD = '''    if is_absolute_path_exists or vision_tower.startswith("openai") or vision_tower.startswith("laion") or "ShareGPT4V" in vision_tower:
        if use_s2:
            return CLIPVisionTowerS2(vision_tower, args=vision_tower_cfg, **kwargs)
        else:
            return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
    elif "siglip" in vision_tower:
        return SigLipVisionTower(vision_tower, vision_tower_cfg=vision_tower_cfg, **kwargs)
'''

NEW = '''    # Route known tower families before the generic local-path branch. Otherwise
    # an absolute local SigLIP path is incorrectly constructed as CLIPVisionTower.
    if "siglip" in vision_tower.lower():
        return SigLipVisionTower(vision_tower, vision_tower_cfg=vision_tower_cfg, **kwargs)
    elif is_absolute_path_exists or vision_tower.startswith("openai") or vision_tower.startswith("laion") or "ShareGPT4V" in vision_tower:
        if use_s2:
            return CLIPVisionTowerS2(vision_tower, args=vision_tower_cfg, **kwargs)
        else:
            return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
'''

LOOP_SIGNATURE = '''    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
'''

REGULAR_LOOP = LOOP_SIGNATURE + '''        # The repository's copied MeZO loop has unresolved Trainer globals. This
        # experiment uses regular LoRA, so delegate that mode to the pinned
        # transformers.Trainer implementation and retain the custom loop only for zo.
        if self.trainer_mode == "regular":
            return super()._inner_training_loop(
                batch_size=batch_size,
                args=args,
                resume_from_checkpoint=resume_from_checkpoint,
                trial=trial,
                ignore_keys_for_eval=ignore_keys_for_eval,
            )
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llava-repo", required=True)
    args = parser.parse_args()
    repo = Path(args.llava_repo).resolve()
    path = repo / "llava/model/multimodal_encoder/builder.py"
    backup = path.with_name("builder.upstream.py")
    text = path.read_text(encoding="utf-8")
    if NEW in text:
        print(f"LLaVA vision builder already patched: {path}")
    else:
        if OLD not in text:
            raise RuntimeError(f"Refusing to patch unexpected builder source: {path}")
        if not backup.exists():
            shutil.copy2(path, backup)
        temp = path.with_suffix(".py.tmp")
        temp.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
        os.replace(temp, path)
        print(f"Patched local SigLIP routing: {path}; backup={backup}")

    trainer_path = repo / "llava/train/llava_trainer.py"
    trainer_backup = trainer_path.with_name("llava_trainer.upstream.py")
    trainer_text = trainer_path.read_text(encoding="utf-8")
    if "import math\n" in trainer_text:
        print(f"LLaVA trainer math import already present: {trainer_path}")
    else:
        if not trainer_text.startswith("import os\n"):
            raise RuntimeError(f"Refusing to patch unexpected trainer source: {trainer_path}")
        if not trainer_backup.exists():
            shutil.copy2(trainer_path, trainer_backup)
        temp = trainer_path.with_suffix(".py.tmp")
        temp.write_text(trainer_text.replace("import os\n", "import os\nimport math\n", 1), encoding="utf-8")
        os.replace(temp, trainer_path)
        print(f"Patched missing math import: {trainer_path}; backup={trainer_backup}")

    trainer_text = trainer_path.read_text(encoding="utf-8")
    if REGULAR_LOOP in trainer_text:
        print(f"Regular mode already delegates to transformers Trainer: {trainer_path}")
    else:
        if trainer_text.count(LOOP_SIGNATURE) != 1:
            raise RuntimeError(f"Refusing to patch unexpected training loop source: {trainer_path}")
        if not trainer_backup.exists():
            shutil.copy2(trainer_path, trainer_backup)
        temp = trainer_path.with_suffix(".py.tmp")
        temp.write_text(trainer_text.replace(LOOP_SIGNATURE, REGULAR_LOOP, 1), encoding="utf-8")
        os.replace(temp, trainer_path)
        print(f"Delegated regular mode to pinned transformers Trainer: {trainer_path}")


if __name__ == "__main__":
    main()

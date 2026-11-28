from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


DATASET_INFO_ENTRY = {
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"},
    "tags": {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare remote LLaMAFactory configs for Qwen3-VL QA -> ReasoningVQA curriculum."
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("/home/ma-user/work/reasoningVQA"),
    )
    parser.add_argument("--run-id", default="20260628_qwen3vl5k_reason10k")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_curriculum(base=args.base, run_id=args.run_id)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_curriculum(*, base: Path, run_id: str) -> dict[str, Any]:
    base = base.expanduser()
    managed = base / "managed"
    data_dir = managed / "40_llamafactory" / "data"
    train_data_dir = data_dir / "train_mini"
    config_dir = managed / "40_llamafactory" / "configs" / "train_mini"
    result_dir = managed / "50_training_results" / "curriculum_qwen3vl5k_reason10k"
    log_dir = result_dir / "logs"
    synthetic_dir = managed / "20_synthetic" / "train_mini"

    qwen_sharegpt = train_data_dir / "train_mini_qwen3vl_answer_conditioned_qa_5k_sharegpt.json"
    caption_sharegpt = train_data_dir / "train_mini_qwen3vl_rich_caption_aux_5k_sharegpt.json"
    reason_sharegpt = train_data_dir / "train_mini_strict_v2_10k_balanced_openended_sharegpt.json"
    dataset_info = data_dir / "dataset_info.json"

    update_dataset_info(
        dataset_info,
        {
            "train_mini_qwen3vl_rich_caption_aux_5k": caption_sharegpt.relative_to(data_dir),
            "train_mini_qwen3vl_answer_conditioned_qa_5k": qwen_sharegpt.relative_to(data_dir),
            "train_mini_strict_v2_10k_balanced_openended": reason_sharegpt.relative_to(data_dir),
        },
        backup_suffix=f".bak_qwen3vl_curriculum_{run_id}",
    )

    stage0_output = result_dir / "stage0_rich_caption5k_qwen2_5_vl_7b_lora_b16"
    stage1_output = result_dir / "stage1_qwen3vl5k_qwen2_5_vl_7b_lora_b16"
    stage2_output = result_dir / "stage2_reason10k_from_qwen3vl5k_qwen2_5_vl_7b_lora_b12_ga2"
    stage0_config = config_dir / "qwen2_5_vl_7b_lora_curriculum_stage0_rich_caption5k_b16.yaml"
    stage1_config = config_dir / "qwen2_5_vl_7b_lora_curriculum_stage1_qwen3vl5k_b16.yaml"
    stage2_config = config_dir / "qwen2_5_vl_7b_lora_curriculum_stage2_reason10k_from_qwen3vl5k_b12_ga2.yaml"
    generation_output = base / f"qwen3vl_answer_conditioned_qa_5k_{run_id}"
    generation_link = synthetic_dir / "qwen3vl_answer_conditioned_qa_5k"
    generation_source = synthetic_dir / "qwen3vl_answer_conditioned_source_6500_balanced.jsonl"
    runner = result_dir / "run_qwen3vl5k_reason10k_curriculum.sh"
    continuation_runner = result_dir / "continue_after_generation_with_stage0.sh"

    write_text(stage0_config, stage_config_text(
        dataset="train_mini_qwen3vl_rich_caption_aux_5k",
        output_dir=stage0_output,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        preprocessing_num_workers=96,
    ))
    write_text(stage1_config, stage_config_text(
        dataset="train_mini_qwen3vl_answer_conditioned_qa_5k",
        output_dir=stage1_output,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        preprocessing_num_workers=96,
        adapter_name_or_path=stage0_output,
    ))
    write_text(stage2_config, stage_config_text(
        dataset="train_mini_strict_v2_10k_balanced_openended",
        output_dir=stage2_output,
        per_device_train_batch_size=12,
        gradient_accumulation_steps=2,
        preprocessing_num_workers=128,
        adapter_name_or_path=stage1_output,
    ))
    write_text(runner, runner_script_text(
        generation_source=generation_source,
        generation_output=generation_output,
        generation_link=generation_link,
        qwen_sharegpt=qwen_sharegpt,
        caption_sharegpt=caption_sharegpt,
        dataset_info=dataset_info,
        stage0_config=stage0_config,
        stage1_config=stage1_config,
        stage2_config=stage2_config,
        stage0_output=stage0_output,
        stage1_output=stage1_output,
        stage2_output=stage2_output,
        log_dir=log_dir,
        wait_for_existing_generation=False,
    ))
    write_text(continuation_runner, runner_script_text(
        generation_source=generation_source,
        generation_output=generation_output,
        generation_link=generation_link,
        qwen_sharegpt=qwen_sharegpt,
        caption_sharegpt=caption_sharegpt,
        dataset_info=dataset_info,
        stage0_config=stage0_config,
        stage1_config=stage1_config,
        stage2_config=stage2_config,
        stage0_output=stage0_output,
        stage1_output=stage1_output,
        stage2_output=stage2_output,
        log_dir=log_dir,
        wait_for_existing_generation=True,
    ))
    runner.chmod(0o755)
    continuation_runner.chmod(0o755)

    return {
        "dataset_info": str(dataset_info),
        "dataset_keys": [
            "train_mini_qwen3vl_rich_caption_aux_5k",
            "train_mini_qwen3vl_answer_conditioned_qa_5k",
            "train_mini_strict_v2_10k_balanced_openended",
        ],
        "caption_sharegpt": str(caption_sharegpt),
        "qwen_sharegpt": str(qwen_sharegpt),
        "reason_sharegpt": str(reason_sharegpt),
        "stage0_config": str(stage0_config),
        "stage1_config": str(stage1_config),
        "stage2_config": str(stage2_config),
        "runner": str(runner),
        "continuation_runner": str(continuation_runner),
        "generation_output": str(generation_output),
        "generation_link": str(generation_link),
        "result_dir": str(result_dir),
        "log_dir": str(log_dir),
    }


def update_dataset_info(
    path: Path,
    dataset_files: dict[str, Path],
    *,
    backup_suffix: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        backup = path.with_name(path.name + backup_suffix)
        if not backup.exists():
            shutil.copy2(path, backup)
    else:
        data = {}
    for dataset_name, relative_file in dataset_files.items():
        entry = dict(DATASET_INFO_ENTRY)
        entry["columns"] = dict(DATASET_INFO_ENTRY["columns"])
        entry["tags"] = dict(DATASET_INFO_ENTRY["tags"])
        entry["file_name"] = str(relative_file)
        data[dataset_name] = entry
    write_json(path, data)


def stage_config_text(
    *,
    dataset: str,
    output_dir: Path,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    preprocessing_num_workers: int,
    adapter_name_or_path: Path | None = None,
) -> str:
    adapter_block = ""
    if adapter_name_or_path is not None:
        adapter_block = (
            f"adapter_name_or_path: {adapter_name_or_path}\n"
            "create_new_adapter: false\n"
        )
    return (
        "model_name_or_path: /home/ma-user/work/vlm/Qwen2.5-VL-7B-Instruct\n"
        "stage: sft\n"
        "do_train: true\n"
        "finetuning_type: lora\n"
        "lora_rank: 16\n"
        "lora_alpha: 32\n"
        "lora_dropout: 0.05\n"
        "lora_target: all\n"
        "template: qwen2_vl\n"
        "dataset_dir: /home/ma-user/work/reasoningVQA/managed/40_llamafactory/data\n"
        "overwrite_cache: true\n"
        "overwrite_output_dir: true\n"
        "cutoff_len: 2048\n"
        "learning_rate: 5.0e-05\n"
        "lr_scheduler_type: cosine\n"
        "warmup_ratio: 0.03\n"
        "plot_loss: true\n"
        "report_to: none\n"
        "fp16: true\n"
        "bf16: false\n"
        "num_train_epochs: 1.0\n"
        "low_cpu_mem_usage: false\n"
        "image_max_pixels: 589824\n"
        "image_min_pixels: 1024\n"
        "dataloader_num_workers: 8\n"
        f"{adapter_block}"
        f"dataset: {dataset}\n"
        f"preprocessing_num_workers: {preprocessing_num_workers}\n"
        f"per_device_train_batch_size: {per_device_train_batch_size}\n"
        f"gradient_accumulation_steps: {gradient_accumulation_steps}\n"
        "logging_steps: 5\n"
        "save_steps: 100\n"
        f"output_dir: {output_dir}\n"
    )


def runner_script_text(
    *,
    generation_source: Path,
    generation_output: Path,
    generation_link: Path,
    qwen_sharegpt: Path,
    caption_sharegpt: Path,
    dataset_info: Path,
    stage0_config: Path,
    stage1_config: Path,
    stage2_config: Path,
    stage0_output: Path,
    stage1_output: Path,
    stage2_output: Path,
    log_dir: Path,
    wait_for_existing_generation: bool = False,
) -> str:
    generation_block = generation_script_block(
        generation_source=generation_source,
        generation_output=generation_output,
        generation_link=generation_link,
        qwen_sharegpt=qwen_sharegpt,
        dataset_info=dataset_info,
        wait_for_existing_generation=wait_for_existing_generation,
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
echo ===QWEN3VL5K_CURRICULUM_START===
date
mkdir -p {generation_output} {qwen_sharegpt.parent} {caption_sharegpt.parent} {generation_link.parent} {log_dir}
{generation_block}
echo ===CAPTION_AUX_MATERIALIZE_START===
date
/home/ma-user/work/envs/qwen3vl_gen/bin/python /home/ma-user/work/reasoningVQA/managed/scripts/materialize_qwen3vl_caption_aux.py \\
  --input-jsonl {generation_output / "raw.jsonl"} \\
  --output {caption_sharegpt} \\
  --summary-output {generation_output / "caption_aux_summary.json"} \\
  --dataset-info {dataset_info} \\
  --dataset-name train_mini_qwen3vl_rich_caption_aux_5k
/home/ma-user/work/envs/qwen3vl_gen/bin/python - <<'PY'
import json
from pathlib import Path
summary = json.loads(Path("{generation_output / "caption_aux_summary.json"}").read_text(encoding="utf-8"))
assert summary["status"] == "pass", summary
assert summary["written"] == 5000, summary
print(json.dumps({{"event": "caption_aux_quality_pass", "written": summary["written"]}}, ensure_ascii=False, sort_keys=True))
PY
echo ===CAPTION_AUX_MATERIALIZE_DONE===
date
echo ===STAGE0_CONFIG===
cat {stage0_config}
echo ===STAGE0_TRAIN_START===
date
/home/ma-user/work/envs/inat_qwen_vl/bin/llamafactory-cli train {stage0_config}
echo ===STAGE0_TRAIN_DONE===
date
test -s {stage0_output / "adapter_model.safetensors"}
echo ===STAGE1_CONFIG===
cat {stage1_config}
echo ===STAGE1_TRAIN_START===
date
/home/ma-user/work/envs/inat_qwen_vl/bin/llamafactory-cli train {stage1_config}
echo ===STAGE1_TRAIN_DONE===
date
test -s {stage1_output / "adapter_model.safetensors"}
echo ===STAGE2_CONFIG===
cat {stage2_config}
echo ===STAGE2_TRAIN_START===
date
/home/ma-user/work/envs/inat_qwen_vl/bin/llamafactory-cli train {stage2_config}
echo ===STAGE2_TRAIN_DONE===
date
test -s {stage2_output / "adapter_model.safetensors"}
echo ===QWEN3VL5K_CURRICULUM_DONE===
date
"""


def generation_script_block(
    *,
    generation_source: Path,
    generation_output: Path,
    generation_link: Path,
    qwen_sharegpt: Path,
    dataset_info: Path,
    wait_for_existing_generation: bool,
) -> str:
    if wait_for_existing_generation:
        return f"""echo ===WAIT_FOR_QWEN3VL_GENERATION===
date
/home/ma-user/work/envs/qwen3vl_gen/bin/python - <<'PY'
import json
import time
from pathlib import Path
summary_path = Path("{generation_output / "summary.json"}")
raw_path = Path("{generation_output / "raw.jsonl"}")
sharegpt_path = Path("{qwen_sharegpt}")
deadline = time.time() + 72 * 3600
while True:
    if summary_path.exists() and raw_path.exists() and sharegpt_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checks = summary["quality_checks"]
        assert checks["status"] == "pass", checks
        assert checks["row_count"] == 5000, checks
        assert checks["caption_in_user_prompt"] == 0, checks
        assert checks["question_answer_leaks"] == 0, checks
        print(json.dumps({{"event": "qwen3vl_quality_pass", "checks": checks}}, ensure_ascii=False, sort_keys=True))
        break
    if time.time() > deadline:
        raise TimeoutError("Timed out waiting for Qwen3-VL 5k generation outputs")
    print(json.dumps({{"event": "waiting_for_qwen3vl_generation", "summary_exists": summary_path.exists()}}, ensure_ascii=False, sort_keys=True), flush=True)
    time.sleep(300)
PY
ln -sfn {generation_output} {generation_link}
pkill -TERM -f '/home/ma-user/work/reasoningVQA/managed/50_training_results/curriculum_qwen3vl5k_reason10k/run_qwen3vl5k_reason10k_curriculum.sh' || true
echo ===QWEN3VL_GENERATION_REUSED===
date"""

    return f"""echo ===QWEN3VL_GENERATION_START===
date
/home/ma-user/work/envs/qwen3vl_gen/bin/python /home/ma-user/work/reasoningVQA/managed/scripts/generate_qwen3vl_answer_conditioned_qa.py \\
  --input-jsonl {generation_source} \\
  --output-jsonl {generation_output / "raw.jsonl"} \\
  --sharegpt-output {qwen_sharegpt} \\
  --summary-output {generation_output / "summary.json"} \\
  --audit-output {generation_output / "audit_sample_200.jsonl"} \\
  --dataset-info {dataset_info} \\
  --dataset-name train_mini_qwen3vl_answer_conditioned_qa_5k \\
  --limit 5000 \\
  --audit-size 200 \\
  --progress-every 50 \\
  --max-new-tokens 160
ln -sfn {generation_output} {generation_link}
echo ===QWEN3VL_GENERATION_DONE===
date
/home/ma-user/work/envs/qwen3vl_gen/bin/python - <<'PY'
import json
from pathlib import Path
summary = json.loads(Path("{generation_output / "summary.json"}").read_text(encoding="utf-8"))
checks = summary["quality_checks"]
assert checks["status"] == "pass", checks
assert checks["row_count"] == 5000, checks
assert checks["caption_in_user_prompt"] == 0, checks
assert checks["question_answer_leaks"] == 0, checks
print(json.dumps({{"event": "qwen3vl_quality_pass", "checks": checks}}, ensure_ascii=False, sort_keys=True))
PY
"""


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

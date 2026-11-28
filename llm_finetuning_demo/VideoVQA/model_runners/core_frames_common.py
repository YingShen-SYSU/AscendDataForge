"""Model-agnostic frozen core-frame manifest and prompt helpers."""

import hashlib
import json
from pathlib import Path


EVIDENCE_CUE = "Please provide evidence to help answer the question."
ANSWER_CUE = "Please answer the question with the help of evidence."
DIRECT_ANSWER_CUE = "Please answer the question."
STRICT_STAGE2_INSTRUCTIONS = """Instructions:
- Answer using only claims directly supported by the images or verified observations.
- Do not add unstated actions, intentions, emotions, causes, outcomes, or domain-specific processes.
- Do not treat assumptions contained in the question as verified facts."""


def read_rows(path):
    path = Path(path)
    if path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not isinstance(rows, list) or not rows:
        raise ValueError("annotations must be a non-empty JSON/JSONL array")
    return rows


def row_id(row):
    raw = json.dumps(
        [
            row["video_path"],
            row["question"],
            row["answer"],
            row.get("options", []),
            row.get("correct_answer"),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_images(row, image_root):
    output = []
    values = row.get("keyframes_path") or row.get("core_frames_paths") or []
    for value in values:
        path = Path(value)
        path = path if path.is_absolute() else Path(image_root) / path
        if not path.is_file():
            raise FileNotFoundError(path)
        output.append(path)
    if not output:
        raise ValueError(f"row {row_id(row)} has no core-frame paths")
    return output


def load_evidence_predictions(path, rows):
    if path is None:
        return None
    predictions = read_rows(path)
    expected = [row_id(row) for row in rows]
    observed = [str(item.get("id")) for item in predictions]
    if observed != expected or len(observed) != len(set(observed)):
        raise ValueError("evidence predictions do not match annotation IDs/order")
    mapping = {}
    for item in predictions:
        value = str(item.get("prediction", "")).strip()
        if not value:
            raise ValueError(f"empty generated evidence for {item.get('id')}")
        mapping[str(item["id"])] = value
    return mapping


def prompt_text(row, mode, generated_evidence=None, strict_stage2=False):
    question = str(row["question"])
    if mode == "evidence":
        return f"{question}\n{EVIDENCE_CUE}"
    if mode == "direct_answer":
        return f"{question}\n{DIRECT_ANSWER_CUE}"
    if mode == "answer":
        if not generated_evidence:
            raise ValueError("answer mode requires non-empty generated evidence")
        prompt = f"{question}\nEvidence:\n{generated_evidence}\n{ANSWER_CUE}"
        return f"{prompt}\n\n{STRICT_STAGE2_INSTRUCTIONS}" if strict_stage2 else prompt
    raise ValueError(f"unknown prompt mode: {mode}")


def target_text(row, stage):
    return str(row["evidence"] if stage == "evidence" else row["answer"])


def patch_minicpm_processor_stats(processor):
    """Keep MiniCPM-V2.6's custom processor compatible with Transformers 4.49."""
    image_processor = processor.image_processor
    for name in ("mean", "std"):
        value = getattr(image_processor, name)
        if hasattr(value, "tolist"):
            setattr(image_processor, name, value.tolist())


def patch_peft_dispatch():
    import inspect

    from peft.tuners.lora.layer import dispatch_default
    from peft.tuners.lora.model import LoraModel

    dispatch_parameters = inspect.signature(dispatch_default).parameters

    def create(config, adapter_name, target, **kwargs):
        config_keyword = "lora_config" if "lora_config" in dispatch_parameters else "config"
        module = dispatch_default(
            target,
            adapter_name,
            **{config_keyword: config},
            **kwargs,
        )
        if module is None:
            raise TypeError(type(target))
        return module

    LoraModel._create_new_module = staticmethod(create)

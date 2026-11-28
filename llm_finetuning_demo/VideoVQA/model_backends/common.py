import sys


def require_mapping(parent, key):
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def require(section, key):
    value = section.get(key)
    if value is None or value == "":
        raise ValueError(f"missing config value: {key}")
    return value


def csv_gpus(value):
    if not isinstance(value, list) or not value or not all(
        isinstance(item, int) and item >= 0 for item in value
    ):
        raise ValueError("gpus must be a non-empty list of non-negative integers")
    return ",".join(str(item) for item in value)


def model_section(config):
    return require_mapping(config, "model")


def backend_options(config):
    value = model_section(config).get("backend_options", {})
    if not isinstance(value, dict):
        raise ValueError("model.backend_options must be a mapping")
    return value


def runtime_python(config):
    global_runtime = config.get("runtime", {})
    if global_runtime and not isinstance(global_runtime, dict):
        raise ValueError("runtime must be a mapping")
    return str(global_runtime.get("python") or sys.executable)


def route_artifact_paths(config, family_slug):
    """Return the shared Route A/direct-answer artifact layout for a model family."""
    root = str(require(require_mapping(config, "output"), "experiment_root")).rstrip("/")
    stage1 = f"{root}/route_a/{family_slug}-stage1"
    stage2 = f"{root}/route_a/{family_slug}-stage2"
    direct = f"{root}/direct_answer/{family_slug}-answer-sft"
    return {
        "root": root,
        "stage1": stage1,
        "stage1_adapter": f"{stage1}/adapter",
        "train_evidence": f"{root}/route_a/generated_evidence_train.jsonl",
        "stage2": stage2,
        "stage2_adapter": f"{stage2}/adapter",
        "direct_answer": direct,
        "direct_answer_adapter": f"{direct}/adapter",
    }

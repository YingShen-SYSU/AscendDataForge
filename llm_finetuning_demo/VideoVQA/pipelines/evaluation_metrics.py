from pathlib import Path

from model_backends.common import require, require_mapping, runtime_python


SUPPORTED_SEMANTIC_PROTOCOL = "videoespresso_multimodal_api_semantic_v1"


def _require_bool(mapping, key, default):
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"evaluation.metrics.{key} must be boolean")
    return value


def _semantic_config(metrics, outputs):
    semantic = metrics.get("semantic", {})
    if not isinstance(semantic, dict):
        raise ValueError("evaluation.metrics.semantic must be a mapping")
    enabled = semantic.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("evaluation.metrics.semantic.enabled must be boolean")
    if not enabled:
        return None
    required = ("protocol", "threshold", "api")
    missing = [key for key in required if semantic.get(key) in (None, "")]
    if missing:
        raise ValueError(f"semantic evaluation is missing explicit fields: {missing}")
    if semantic["protocol"] != SUPPORTED_SEMANTIC_PROTOCOL:
        raise ValueError(
            f"unsupported semantic protocol: {semantic['protocol']!r}; "
            f"expected {SUPPORTED_SEMANTIC_PROTOCOL!r}"
        )
    api = semantic["api"]
    if not isinstance(api, dict):
        raise ValueError("evaluation.metrics.semantic.api must be a mapping")
    api_missing = [key for key in ("base_url", "api_key_env", "model") if not str(api.get(key, "")).strip()]
    if api_missing:
        raise ValueError(f"semantic API information must be filled by the user: {api_missing}")
    threshold = semantic["threshold"]
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 100:
        raise ValueError("evaluation.metrics.semantic.threshold must be within [0, 100]")
    if semantic.get("repeats", 1) != 1:
        raise ValueError("public Semantic Judge evaluation is fixed to exactly one run")
    if "aggregation" in semantic:
        raise ValueError("semantic best/worst aggregation is not part of the public evaluation")
    arms = semantic.get("arms", ["base", "route_a"])
    if not isinstance(arms, list) or len(arms) != 2 or len(set(arms)) != 2:
        raise ValueError("evaluation.metrics.semantic.arms must contain two distinct route names")
    unknown = [arm for arm in arms if arm not in outputs]
    if unknown:
        raise ValueError(f"semantic evaluation references disabled prediction routes: {unknown}")
    return {**semantic, "api": api, "arms": arms}


def build_metric_commands(config, outputs, script_dir, dry_run):
    evaluation = require_mapping(config, "evaluation")
    metrics = evaluation.get("metrics")
    if metrics is None:
        return []
    if not isinstance(metrics, dict):
        raise ValueError("evaluation.metrics must be a mapping")
    if "token_f1" in metrics:
        raise ValueError("Token-F1 is not part of the public evaluation")
    if not outputs:
        raise ValueError("evaluation metrics require at least one enabled prediction route")
    annotations = str(require(evaluation, "annotations"))
    image_root = str(require(evaluation, "image_root"))
    root = Path(str(require(require_mapping(config, "output"), "experiment_root")))
    eval_root = root / "evaluation" / str(evaluation.get("name", "official500"))
    audit_root = eval_root / "evaluation_audit"
    python = runtime_python(config)
    commands = []
    if _require_bool(metrics, "structural_validation", True):
        for route, prediction in outputs.items():
            command = [
                python, str(script_dir / "validate_prediction_set.py"),
                "--annotations", annotations,
                "--predictions", str(prediction),
                "--route", route,
                "--output", str(audit_root / f"{route}.validation.json"),
            ]
            if dry_run:
                command.append("--dry-run")
            commands.append(command)

    semantic = _semantic_config(metrics, outputs)
    if semantic is None:
        return commands
    arm_a, arm_b = semantic["arms"]
    semantic_root = audit_root / "semantic"
    judge = [
        python, str(script_dir / "judge_videoespresso_semantic_api.py"),
        "--manifest", annotations,
        "--image-root", image_root,
        "--base-answers", str(outputs[arm_a]),
        "--route-a-answers", str(outputs[arm_b]),
        "--output-root", str(semantic_root),
        "--api-base-url", str(semantic["api"]["base_url"]),
        "--api-key-env", str(semantic["api"]["api_key_env"]),
        "--api-model", str(semantic["api"]["model"]),
        "--workers", str(semantic.get("workers", 4)),
        "--timeout", str(semantic.get("timeout", 120)),
        "--retries", str(semantic.get("retries", 2)),
        "--max-tokens", str(semantic.get("max_tokens", 1200)),
        "--threshold", str(semantic["threshold"]),
    ]
    if evaluation.get("expected_rows") is not None:
        judge += ["--expected-rows", str(evaluation["expected_rows"])]
    if dry_run:
        judge.append("--dry-run")
    commands.append(judge)
    validate = [
        python, str(script_dir / "validate_semantic_api_independent.py"),
        "--manifest", annotations,
        "--image-root", image_root,
        "--base-answers", str(outputs[arm_a]),
        "--route-a-answers", str(outputs[arm_b]),
        "--metadata", str(semantic_root / "metadata.json"),
        "--judgments", str(semantic_root / "judgments.jsonl"),
        "--summary", str(semantic_root / "summary.json"),
        "--output", str(semantic_root / "independent_validation.json"),
        "--protocol", str(semantic["protocol"]),
        "--judge-model", str(semantic["api"]["model"]),
    ]
    if evaluation.get("expected_rows") is not None:
        validate += ["--expected-rows", str(evaluation["expected_rows"])]
    if dry_run:
        validate.append("--dry-run")
    commands.append(validate)
    return commands

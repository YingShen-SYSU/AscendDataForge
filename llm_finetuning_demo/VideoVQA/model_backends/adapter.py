from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class BackendAdapter:
    """Validated model-family boundary exposed to the public pipeline."""

    name: str
    module: ModuleType

    @classmethod
    def from_module(cls, name, module):
        has_full_train = callable(getattr(module, "build_train_commands", None))
        has_staged_train = all(
            callable(getattr(module, operation, None))
            for operation in ("build_train_stage_command", "build_train_evidence_command")
        )
        if not has_full_train and not has_staged_train:
            raise TypeError(
                f"backend {name!r} must implement build_train_commands or both "
                "build_train_stage_command and build_train_evidence_command"
            )
        if not callable(getattr(module, "build_evaluate_commands", None)):
            raise TypeError(f"backend {name!r} must implement build_evaluate_commands")
        return cls(name=name, module=module)

    def build_train_commands(self, config, script_dir, config_path, dry_run):
        full_builder = getattr(self.module, "build_train_commands", None)
        if callable(full_builder):
            return full_builder(config, script_dir, config_path, dry_run)

        training = config.get("training", {})
        smoke = training.get("smoke")
        workflow = str(training.get("workflow", "route_a"))
        if workflow == "direct_answer_sft":
            if smoke is not None:
                raise ValueError("training.smoke is not supported with direct_answer_sft")
            builder = getattr(self.module, "build_train_direct_answer_command", None)
            if not callable(builder):
                raise ValueError(f"backend {self.name!r} lacks direct-answer SFT support")
            return [builder(config, script_dir, config_path, dry_run)]
        if workflow != "route_a":
            raise ValueError(f"unsupported training.workflow: {workflow}")
        if smoke is not None:
            if not isinstance(smoke, dict):
                raise ValueError("training.smoke must be a mapping")
            stage = str(smoke.get("stage", "stage1"))
            if stage not in {"stage1", "stage2"}:
                raise ValueError("training.smoke.stage must be stage1 or stage2")
            return [
                self.module.build_train_stage_command(
                    config=config,
                    stage=stage,
                    script_dir=script_dir,
                    config_path=config_path,
                    dry_run=dry_run,
                )
            ]
        if training.get("start_stage") == "stage2":
            return [
                self.module.build_train_stage_command(
                    config, "stage2", script_dir, config_path, dry_run
                )
            ]
        return [
            self.module.build_train_stage_command(
                config, "stage1", script_dir, config_path, dry_run
            ),
            self.module.build_train_evidence_command(config, script_dir, dry_run),
            self.module.build_train_stage_command(
                config, "stage2", script_dir, config_path, dry_run
            ),
        ]

    def build_evaluate_commands(self, config, script_dir, config_path, dry_run):
        del config_path
        inference = self.module.build_evaluate_commands(config, script_dir, dry_run)
        output_builder = getattr(self.module, "evaluation_outputs", None)
        outputs = output_builder(config) if callable(output_builder) else self._default_evaluation_outputs(config)
        from pipelines.evaluation_metrics import build_metric_commands

        return [*inference, *build_metric_commands(config, outputs, script_dir, dry_run)]

    @staticmethod
    def _default_evaluation_outputs(config):
        evaluation = config.get("evaluation", {})
        root = str(config["output"]["experiment_root"]).rstrip("/")
        root = f"{root}/evaluation/{evaluation.get('name', 'official500')}"
        outputs = {}
        if evaluation.get("run_base", True):
            outputs["base"] = f"{root}/base_predictions.jsonl"
        if evaluation.get("run_route_a", True):
            outputs["route_a"] = f"{root}/route_a_predictions.jsonl"
        if evaluation.get("run_direct_answer_sft", False):
            outputs["direct_answer_sft"] = f"{root}/direct_answer_sft_predictions.jsonl"
        return outputs

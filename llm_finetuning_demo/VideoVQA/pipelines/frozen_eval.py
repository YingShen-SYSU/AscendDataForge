def build_evaluate_commands(config,backend,script_dir,config_path,dry_run):
    """Delegate through the validated backend contract without model-name branches."""
    return backend.build_evaluate_commands(
        config, script_dir, config_path, dry_run
    )

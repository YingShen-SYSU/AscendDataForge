# VideoEspresso shared implementation

Canonical server path:

```text
AscendDataForge/llm_finetuning_demo/VideoVQA
```

There are no separate 1k, 5k, or 20k implementations. Dataset size is derived from the annotation file. Experiment-specific state remains under each experiment root and is supplied through YAML paths.

Primary entrypoint:

```bash
/data/wenjt/conda_envs/videoespresso-common/bin/python run_pipeline.py --config CONFIG train
/data/wenjt/conda_envs/videoespresso-common/bin/python run_pipeline.py --config CONFIG evaluate
/data/wenjt/conda_envs/videoespresso-common/bin/python run_pipeline.py --config CONFIG all
```

`run_pipeline.py` owns only config loading, config freezing, action dispatch, command printing, and execution. `model.backend` selects a model-family runner through `model_backends/registry.py`.

## Source layout

- `run_pipeline.py`, `pipelines/`, and `model_backends/` contain the maintained orchestration core.
- Root-level train, inference, and validation scripts are runtime implementations used by the registered backends.
- `tools/data_preparation/` contains selective archive acquisition, extraction, and Bench-hard materialization utilities.
- `configs/` uses purpose-based names. Model versions, dataset row counts, run dates, and rerun sequence numbers remain in configuration content or provenance, not filenames.

Registered runners:

- `llava_qwen`: preserves the existing Route A Stage 1 → generated evidence → Stage 2 training and frozen evaluation wrappers.
- `qwen2_5_vl`: Qwen2.5-VL single-device LoRA training and sharded inference.
- `qwen2_5_vl_32b`: Qwen2.5-VL multi-device LoRA training and inference.
- `minicpm_v2_6`: MiniCPM-V2.6 LoRA training and sharded inference.

Backend-specific code owns model loading, prompt/media formatting, forward/backward behavior, and the upstream training or inference CLI. Dataset paths, model paths, runtimes, and hyperparameters remain in YAML.

LLaVA config:

```yaml
model:
  backend: llava_qwen
  llava_repo: /code/LLaVA-NeXT
  base_model: /models/model-x
  vision_tower: /models/siglip-x
runtime:
  python: /data/wenjt/conda_envs/videoespresso-llava/bin/python
```

Qwen config:

```yaml
model:
  backend: qwen2_5_vl
  base_model: /models/Qwen2.5-VL-7B-Instruct
  backend_options:
    # Model-family processor options only; data/model paths stay in YAML.
runtime:
  python: /data/wenjt/conda_envs/vid-ops/bin/python
```

All registered modules are validated through `model_backends.BackendAdapter`. A backend
must expose either a complete `build_train_commands` implementation or the standard
stage/evidence operations, plus `build_evaluate_commands`. Adding a model family requires
one conforming module and one registry entry; the public pipeline does not branch on model
names.

Evaluation metrics are opt-in. Omitting `evaluation.metrics` preserves inference-only
behavior. A complete validated graph is enabled explicitly:

```yaml
evaluation:
  expected_rows: 500
  metrics:
    structural_validation: true
    semantic:
      enabled: true
      protocol: videoespresso_multimodal_api_semantic_v1
      threshold: 80
      repeats: 1
      arms: [base, route_a]
      api:
        base_url: ""       # User must fill, e.g. https://provider.example/v1
        api_key_env: ""    # User must fill; value is an environment-variable name
        model: ""          # User must fill with a multimodal model ID
```

The public pipeline runs Semantic Judge exactly once and independently validates that
single judgment artifact. Token-F1 and best/worst repeat aggregation are not part of
the public evaluation. All prediction and validation outputs are create-only.

The judge uses an OpenAI-compatible `/chat/completions` API and sends all core frames
as image inputs. The API key itself is read only from the named environment variable;
it is never written to YAML, commands, metadata, or judgment artifacts. Blank API
fields fail before inference starts.

Reusable contract and evaluation-helper tests:

```bash
cd AscendDataForge/llm_finetuning_demo/VideoVQA
PYTHONDONTWRITEBYTECODE=1 \
  /data/wenjt/conda_envs/videoespresso-common/bin/python -m unittest discover -s tests -v
```

The public source tree is versioned in Git. Historical backups and retired bridge code
live under `/data/wenjt/vid-ops/audit-backups/` rather than beside active runtime code.

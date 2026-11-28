# VIDEOESPRESSO-VVQA-EVAL-20260713 Implementation

This bundle creates and validates the canonical 99-video VideoEspresso VideoVQA evaluation set, renders a semantic-review queue, freezes reviewed manifests, runs matched Qwen2.5-VL/Qwen3-VL inference, and aggregates metrics. It also contains a separate, immutable reproduction route for the current 1,382-row official `bench_hard.json`.

Server code target:

```text
/home/wenjt/project/mindsdk-referenceapps/AscendDataForge/scripts/evaluation/videoespresso_20260713/
```

Server artifact root:

```text
/data/wenjt/vid-ops/evaluations/VIDEOESPRESSO-VVQA-EVAL-20260713/
```

The bundle never treats the existing 500-row exports as the complete evaluation set. It rebuilds rows from the 99 per-video Step3 artifacts and joins quality by `(sample_id, qa_id)`.

## Order of execution

```text
build_videoespresso_eval_manifest.py
  -> canonical_all.jsonl
  -> answer_eval_candidates.jsonl
  -> evidence_clean_candidates.jsonl
  -> semantic_review_queue.jsonl
  -> semantic_review_decisions.template.jsonl
  -> audit_summary.json

render_videoespresso_review_sheets.py
  -> review_sheets/*.jpg

expand_videoespresso_review_queue.py
  -> expands any major/critical failure from the clean stratified sample to its full source/task/axis stratum

freeze_videoespresso_eval_manifest.py
  -> requires the passed hard-audit summary and exact canonical/review hashes
  -> answer_eval.jsonl
  -> evidence_clean.jsonl
  -> freeze_summary.json

evaluate_videoespresso_qwen.py
  -> predictions/*.jsonl + sidecar metadata

videoespresso_strict_pyav.py
  -> uniformly decodes only requested frames with PyAV, one decoder thread, and preserves real FFmpeg exceptions

diagnose_videoespresso_decoder.py
  -> exposes exceptions masked by torchvision's removed av.AVError handler

merge_videoespresso_recovery.py
  -> merges immutable base successes with the exact unresolved recovery set and enforces 468/468

aggregate_videoespresso_eval.py
  -> metrics/*.json + *.md

run_videoespresso_qwen_eval.sh
  -> fail-closed GPU/cache/output launcher for one-row, three-row, and full runs
```

Failed artifacts are immutable. Set `VIDEOESPRESSO_ATTEMPT_TAG=<version>` to create a versioned retry directory instead of overwriting an existing model/mode output.
The `smoke_short` mode targets frozen row index 21, the nine-frame edge case, and verifies the adaptive policy `min(16, largest valid even frame count)` before a versioned full retry. Frame count comes from the audited `nb_frames`; when a container omits it, the evaluator records and uses `round(duration_sec * avg_frame_rate)`.
The `smoke_missing_frames` mode targets frozen row index 129 and verifies that duration/FPS fallback with both model families.
The `smoke_awa11` mode targets frozen row index 439 (`ve500_453:qa_000001`). The `recovery29` mode evaluates exactly indices 439-467; both modes require an explicit attempt tag.

PyAV 17 removed `av.AVError`, while torchvision 0.20.1 still references it and also materializes every decoded frame before sampling. The strict backend avoids both failure modes: it decodes sequentially, RGB-converts only the uniformly selected frames, limits decoder threads to one, and raises a chained `StrictPyAVDecodeError` on any missing/corrupt target frame. It contains no empty exception handler.

Full evaluation is forbidden until `freeze_summary.json` records `quality_gate_pass: true` and both model smokes pass.
The evaluator independently checks that the selected manifest SHA-256 matches the explicitly selected freeze artifact (`answer_eval` or `official_eval`). When a manifest binds a media SHA-256, the evaluator verifies the effective video bytes before model loading. Qwen2.5-VL uses patch size 14 without video metadata; Qwen3-VL uses patch size 16 with the tensor/metadata contract required by `qwen-vl-utils`. Both paths pass `do_resize=False` after utility-side resizing.

## DeepSeek semantic evaluation: Route A and Route B

The semantic pipeline implements the public open-ended decision rule described by VideoEspresso:

1. Score the model output against the correct reference (`SR`) and three distractors (`SD1..SD3`) on 0-100 semantic similarity.
2. Mark the row incorrect when `SR < 80`.
3. Otherwise mark it incorrect only when any distractor score is strictly greater than `SR`; ties pass.

Route A is the official current dataset route. It normalizes all 1,382 `bench_hard.json` rows, takes the reference from the option selected by `correct_answer`, uses the other three official options as distractors, runs option-free zero-shot video inference, and reports the unweighted mean of the 14 task accuracies on a 0-100 scale. The current JSON has 79 Narrative and 157 Event Dynamic rows, while the paper supplement lists 62 and 174; the report preserves this taxonomy drift rather than silently changing the data.

Route B is an adaptation for the existing 468 rewritten questions. The public paper requires three contextually relevant, linguistically similar, factually distinct distractors followed by joint answer-length standardization, but it does not publish the byte-exact generation prompt, sampling settings, retry procedure, or API call structure. The local implementation therefore labels its two-stage prompt as reconstructed: Stage A creates the three factual contrasts; Stage B returns only four length-balanced option texts, while the program carries Stage-A error labels forward unchanged. This prevents a standardization call from rewriting its own error contract. Stage A uses the paper's qualitative structural requirement without inventing a numeric length cutoff; when a retry response contains only some valid candidates, individually valid and mutually distinct candidates are retained across the audited retries. If every joint retry copies the reference while still producing distinct error specifications, a disclosed recovery call materializes each missing error specification into one complete distractor before Stage B. The local Stage-B validator computes its minimum allowed option length as `max(1, floor(longest_option_tokens * 0.5))`; because of integer flooring, this is not a strict option-to-longest ratio guarantee of at least 0.5. Run metadata binds both prompt hashes and the generator/common implementation hashes.

The paper used GPT-4o. This bundle substitutes `deepseek-v4-flash` for distractor construction, standardization, and semantic scoring, so neither route is described as a byte-exact judge reproduction. DeepSeek V4 defaults to thinking mode; strict JSON calls explicitly send `thinking: {"type": "disabled"}` and `response_format: {"type": "json_object"}`. The API compliance gate is 30 deterministic attempts with 100% raw-JSON, parser, schema, and semantic-sanity success.

Official references:

- Paper: <https://openaccess.thecvf.com/content/CVPR2025/papers/Han_VideoEspresso_A_Large-Scale_Chain-of-Thought_Dataset_for_Fine-Grained_Video_Reasoning_via_CVPR_2025_paper.pdf>
- Supplement: <https://openaccess.thecvf.com/content/CVPR2025/supplemental/Han_VideoEspresso_A_Large-Scale_CVPR_2025_supplemental.pdf>

### Route A commands

```bash
PY=/data/wenjt/conda_envs/vid-ops/bin/python
CODE=/home/wenjt/project/mindsdk-referenceapps/AscendDataForge/scripts/evaluation/videoespresso_20260713
A=/data/wenjt/vid-ops/evaluations/VIDEOESPRESSO-BENCH-HARD-OFFICIAL-1382-V1

PYTHONPATH="$CODE" "$PY" "$CODE/build_videoespresso_official_manifest.py" \
  --bench-hard /data/wenjt/vid-ops/datasets/VideoEspresso-Test/bench_hard.json \
  --video-root /data/wenjt/vid-ops/datasets/VideoEspresso-Test/extracted_v2 \
  --output-dir "$A/manifest" \
  --expected-rows 1382 \
  --media-check full \
  --media-workers 8

"$CODE/run_videoespresso_official_qwen_eval.sh" qwen25 1 smoke1 ds_semantic_v1
"$CODE/run_videoespresso_official_qwen_eval.sh" qwen3 2 smoke1 ds_semantic_v1
"$CODE/run_videoespresso_official_qwen_eval.sh" qwen25 1 full ds_semantic_v1
"$CODE/run_videoespresso_official_qwen_eval.sh" qwen3 2 full ds_semantic_v1

"$CODE/run_videoespresso_deepseek_semantic.sh" official_1382 judge qwen25 full ds_semantic_v1
"$CODE/run_videoespresso_deepseek_semantic.sh" official_1382 judge qwen3 full ds_semantic_v1
"$CODE/run_videoespresso_deepseek_semantic.sh" official_1382 aggregate qwen25 full ds_semantic_v1
"$CODE/run_videoespresso_deepseek_semantic.sh" official_1382 aggregate qwen3 full ds_semantic_v1
"$CODE/run_videoespresso_deepseek_semantic.sh" official_1382 compare shared full ds_semantic_v1
```

`official_eval` is the required freeze key for both A inference and judging. A prediction summary is the evaluator sidecar named `<model>.jsonl.summary.json`, not a rewritten-route recovery summary.

### Route B commands

Use one attempt tag for the shared candidate set, both model judgments, and both metric scopes:

```bash
TAG=rewritten_468_ds_v4flash_v3
CODE=/home/wenjt/project/mindsdk-referenceapps/AscendDataForge/scripts/evaluation/videoespresso_20260713

"$CODE/run_videoespresso_deepseek_semantic.sh" rewritten_468 candidates shared smoke1 "$TAG"
"$CODE/run_videoespresso_deepseek_semantic.sh" rewritten_468 candidates shared full "$TAG"
"$CODE/run_videoespresso_deepseek_semantic.sh" rewritten_468 judge qwen25 full "$TAG"
"$CODE/run_videoespresso_deepseek_semantic.sh" rewritten_468 judge qwen3 full "$TAG"
"$CODE/run_videoespresso_deepseek_semantic.sh" rewritten_468 aggregate qwen25 full "$TAG"
"$CODE/run_videoespresso_deepseek_semantic.sh" rewritten_468 aggregate qwen3 full "$TAG"
```

Route B reads the immutable `merged_strictpyav_v3` predictions and their merge summaries. It reports the 468-row answer-eval accuracy and the 438-row evidence-clean accuracy separately; these are adapted-route results and must not be compared to the paper's 14-task official headline as if they were the same benchmark.

All semantic stages refuse overwrite, bind upstream SHA-256 values, and use per-route/stage/model/attempt locks. `resume` is accepted only when the existing metadata exactly matches the current run contract.

For the full affected verification suite, run:

```bash
cd "$CODE/tests"
PYTHONPATH=.. /data/wenjt/conda_envs/vid-ops/bin/python -m pytest -q
```

## Intended server commands

```bash
PY=/data/wenjt/conda_envs/vid-ops/bin/python
CODE=/home/wenjt/project/mindsdk-referenceapps/AscendDataForge/scripts/evaluation/videoespresso_20260713
DELIVERY=/home/wenjt/project/mindsdk-referenceapps/AscendDataForge/outputs/videoespresso_test_500_delivery_20260707
RUN=/data/wenjt/vid-ops/evaluations/VIDEOESPRESSO-VVQA-EVAL-20260713

$PY "$CODE/build_videoespresso_eval_manifest.py" \
  --delivery-root "$DELIVERY" \
  --output-dir "$RUN/quality_gate" \
  --media-check full \
  --media-workers 4

$PY "$CODE/render_videoespresso_review_sheets.py" \
  --queue "$RUN/quality_gate/semantic_review_queue.jsonl" \
  --output-dir "$RUN/quality_gate/review_sheets"

$PY "$CODE/freeze_videoespresso_eval_manifest.py" \
  --canonical-all "$RUN/quality_gate/canonical_all.jsonl" \
  --audit-summary "$RUN/quality_gate/audit_summary.json" \
  --review-queue "$RUN/quality_gate/semantic_review_queue.jsonl" <expansion-queue-if-any> \
  --decisions <all-versioned-decision-shards> \
  --output-dir "$RUN/frozen"
```

Every production launcher must set `TMPDIR`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, and `XDG_CACHE_HOME` under `$RUN/cache` so `/home` is not used.

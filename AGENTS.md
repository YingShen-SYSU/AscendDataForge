# AscendDataForge Agents

Project root: `/home/wenjt/project/mindsdk-referenceapps/AscendDataForge`.

This file is the parent-level `AGENTS.md` for AscendDataForge. Keep this
project/package's durable rules, memory, workflow notes, and project-specific
skill policy here.

## Memory Policy

- Do not store AscendDataForge long-lived memory in
  `/home/wenjt/project/AGENTS.md`.
- New AscendDataForge memory and rules should be added to this file.
- Deeper package-level `AGENTS.md` files should only add local constraints or
  point back to this file.
- The memory context below is the current project/package memory snapshot.

<claude-mem-context>
# Memory Context

# [AscendDataForge] recent context, 2026-05-15 3:11am GMT+8

Legend: 🎯session 🔴bugfix 🟣feature 🔄refactor ✅change 🔵discovery ⚖️decision 🚨security_alert 🔐security_note
Format: ID TIME TYPE TITLE
Fetch details: get_observations([IDs]) | Search: mem-search skill

Stats: 50 obs (17,598t read) | 0t work

### Apr 25, 2026
S39 OpsQualityAssessor real-data smoke coverage in root repo is verified passing (Apr 25, 9:46 AM)
S29 Ops quality assessor test now runs deterministic CHAIR smoke check (Apr 25, 9:46 AM)
67 9:51a 🔵 Text semantic preservation smoke tests require explicit before/after fields and embedding stubs
68 " 🔵 Visual smoke tests need valid transformed images but can tolerate missing CLIP embeddings differently by metric
69 " 🔵 QAE grounding alignment smoke coverage requires both visual-score and LLM-judge stubs
71 9:53a 🟣 Ops quality assessor test harness gained reusable one-sample smoke runners
72 " ✅ Model-heavy evaluation preference was persisted to project memory
73 " 🔵 QAE evidence-ref helpers are wrappers in utils and implemented in video_qae_materialization_operation
74 9:58a 🔵 Worktree snapshot still contains the baseline BLIP2-only ops quality test
75 " 🔵 Interface review documents unresolved metric implementation gaps
76 " ✅ Reviewer inspection task was opened against the worktree state
80 10:03a 🔴 CHAIR score test now prints subject_mention_rate and subject_mismatch_rate
81 " 🟣 OpsQualityAssessor smoke coverage expanded across remaining metrics
82 " ⚖️ Smoke tests bypass heavyweight model-loading paths with monkeypatches and synthetic embeddings
83 " 🔵 Ray falls back to pickled Python objects for nested crop_image_data_list arrays
84 " ✅ Reviewer approval confirmed the smoke-test change set meets Ralph acceptance criteria
S48 修改 AscendDataForge 的 tests/test_ops_quality_assessor.py，使每个 operation 按中文格式输出评测结果，并确保所有默认评测功能都被实际执行和验证。 (Apr 25, 10:12 AM)
91 12:40p ⚖️ Ops quality assessor test update was split into inspect-edit-verify lanes
92 " 🔵 Ops quality smoke tests cover many metrics but __main__ only runs CHAIR
93 " 🔵 OpsQualityAssessor default metric set contains 10 assessors
94 12:41p 🔵 Metric assessors downgrade invalid inputs into failed results instead of exceptions
95 " ✅ Ops quality test harness began wiring JSON output and default metric enumeration
96 " ✅ Ops quality smoke tests now print Chinese JSON summaries and track full default metric coverage
98 12:42p ✅ Ops quality smoke tests now assert per-suite and aggregate metric coverage
99 " ✅ CHAIR score check now uses the unified Chinese metric output format
100 12:46p 🔵 OpsQualityAssessor output currently exposes only CHAIR metric values
102 12:47p ✅ OpsQualityAssessor smoke suite now enumerates the default metric roster
103 " 🔵 Direct execution path still runs only chair_object_hallucination
104 " 🔵 Most non-CHAIR smoke metrics currently use deterministic stubs
106 12:48p 🔵 AscendDataForge data directory already contains reusable real-text metric fixtures
107 " ⚖️ Direct script execution is being redirected toward all-metric real-data output
108 " ✅ OpsQualityAssessor smoke inputs were refactored around repository data fixtures
109 " 🔵 Script entrypoint still bypasses the new all-metric smoke runner
110 12:49p 🔄 Lightweight text metric smoke test now uses shared fixture and patch helpers
111 12:50p 🔵 Embedding and QAE smoke test still duplicates setup despite new shared helpers
117 12:54p 🔴 OpsQualityAssessor normalization smoke case now uses real repository normalization data
119 1:00p ✅ OpsQualityAssessor direct smoke runner now prints all default metric results
120 " 🔴 OpsQualityAssessor smoke fixtures now use repository data paths for every metric family
121 " 🔵 Verifier approved the all-metric OpsQualityAssessor smoke expansion
123 1:03p 🔵 TextNormalizationOperation mutates the source text field in place
124 " ✅ OpsQualityAssessor smoke test now derives normalization output from the real operation
125 1:04p ✅ OpsQualityAssessor direct smoke run now prints all 10 default metric results
126 " 🔵 Real text normalization smoke path still leaves residual unstandardized patterns
127 1:06p 🔴 CHAIR hallucination smoke test now prints subject rate scores
128 " ✅ OpsQualityAssessor smoke harness now uses real fixtures and patched heavy helpers
129 1:07p 🔴 CHAIR smoke test now passes with printed subject rates
130 " 🔵 OpsQualityAssessor smoke run executes real normalization operator
S57 CHAIR smoke test now passes with printed subject rates (Apr 25, 1:07 PM)
### Apr 26, 2026
215 12:27a 🔵 Pipeline already contains ops_quality assessment entry points
216 " 🔵 OpsQualityAssessor already spans ten metric modules and Megamind fixtures
217 12:29a 🔵 Ops-quality assessor is organized as a metric runner behind a pipeline plugin hook
218 " 🔵 Ops-quality assessment is not auto-enabled in the default pipeline
219 12:56a 🔵 Ops quality design markdown had not been created yet
220 12:57a ✅ Added ops-quality design and pipeline integration markdown
</claude-mem-context>

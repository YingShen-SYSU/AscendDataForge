# AGENT MEMORY — AscendDataForge

## Scope
- Repository: `/home/wenjt/project/mindsdk-referenceapps/AscendDataForge/`
- Purpose: store session memory and execution constraints for this repository.

## Operating constraints
- 任何测试操作都必须在 `conda env: vid-ops` 中执行。
- 修改代码时不要自行执行烟测，除非用户明确要求进行代码测试。
- 模型加载请优先在路径：/data/llm_models 和 /data/wenjt 去寻找本地llm model来进行测试
- `video_image_alignment` 本地语义 embedding 不要使用 InternVL2 hidden-state cosine 作为最终判别；实测黑图、白图、噪声图也会接近 1。优先参考 `/home/wenjt/project/test/test_video_image_alignment_provided.py` 中的 `/data/llm_models/blip2-opt-2.7b` BLIP2 vision-only 实现，只加载 `vision_model.*` 权重用于 image/segment frame embedding。

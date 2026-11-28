#import "@preview/jastylest-zh:0.1.2": *
#import "@preview/pointless-size:0.1.2": zh, zihao
#import "@preview/cjk-unbreak:0.2.3": remove-cjk-break-space

#show: remove-cjk-break-space

#let (article, textsf) = template(
  seriffont: "STIX Two Text",
  seriffont-cjk: "Noto Serif CJK SC",
  sansfont: "Inter",
  sansfont-cjk: "Noto Sans CJK SC",
  monofont: "Fira Code",
  monofont-cjk: "Noto Sans Mono CJK SC",
  mathfont: "STIX Two Math",
  paper: "a4",
  font-size: zh(-4),
  code-font-size: zh(-5),
  title: [多模态数据合成方法接口文档],
  office: [
    #text(size: zh(-3), fill: rgb("667085"), weight: "regular")[Synthetic Data Generation API Reference]
    #linebreak()
    #linebreak()
    #text(size: zh(-4))[中山大学 计算机学院]
  ],
  author: "JunTing Wen, QiRui Jiao, ZhenQing Ling",
  date: none,
)
#show: article

#let ink = rgb("172033")
#let muted = rgb("667085")
#let accent = rgb("1d4ed8")
#let accent-bg = rgb("eff6ff")
#let border = rgb("d0d7e2")
#let danger = rgb("b42318")
#let danger-bg = rgb("fff1f0")
#let ok = rgb("047857")
#let ok-bg = rgb("ecfdf3")
#let warn = rgb("b54708")
#let warn-bg = rgb("fff8e6")
#let surface = rgb("f8fafc")

#set par(
  justify: true,
  leading: 0.72em,
  first-line-indent: (amount: 2em, all: true),
)

#set heading(numbering: "1.")

#show heading.where(level: 1): set text(size: zh(-2), weight: "bold", fill: accent)
#show heading.where(level: 1): set block(above: 1.35em, below: 0.65em, sticky: true)
#show heading.where(level: 2): set text(size: zh(4), weight: "bold", fill: ink)
#show heading.where(level: 2): set block(above: 1.05em, below: 0.35em, sticky: true)
#show heading.where(level: 3): set text(size: zh(-3), weight: "bold", fill: ink)
#show heading.where(level: 3): set block(above: 0.85em, below: 0.3em, sticky: true)

#show outline.entry.where(level: 1): set block(above: 0.55em)
#show outline.entry.where(level: 2): set text(size: zh(-4), fill: muted)

#show table: set table(
  fill: (x, y) => if y == 0 { accent-bg } else { white },
  stroke: 0.45pt + border,
  inset: (x: 7pt, y: 5pt),
  align: left + horizon,
)

#show table: it => block(
  width: 100%,
  above: 0.65em,
  below: 0.85em,
)[
  #set par(justify: false, first-line-indent: 0em)
  #set text(size: zh(-5))
  #it
]

#let callout(title, body, tone: accent, fill: accent-bg) = block(
  width: 100%,
  fill: fill,
  stroke: 0.6pt + border,
  radius: 4pt,
  inset: (x: 10pt, y: 8pt),
  above: 0.8em,
  below: 0.8em,
)[
  #set par(justify: false, first-line-indent: 0em)
  #text(weight: "bold", fill: tone)[#title]
  #v(0.35em)
  #body
]

#let required(value) = if value {
  text(fill: ok, weight: "bold")[是]
} else {
  text(fill: muted)[否]
}

#let tag(label, tone: accent, fill: accent-bg) = box(
  fill: fill,
  stroke: 0.45pt + tone,
  radius: 3pt,
  inset: (x: 0.45em, y: 0.18em),
)[
  #text(size: zh(-6), fill: tone)[#label]
]

#let endpoint(method, path) = block(
  width: 100%,
  fill: surface,
  stroke: 0.6pt + border,
  radius: 4pt,
  inset: (x: 12pt, y: 10pt),
  above: 0.75em,
  below: 0.9em,
)[
  #set par(justify: false, first-line-indent: 0em)
  #tag(method, tone: ok, fill: ok-bg)
  #h(0.7em)
  #text(size: zh(-3), weight: "bold", fill: ink)[#path]
]

#let codeblock(body) = block(
  width: 100%,
  fill: rgb("0f172a"),
  stroke: 0.5pt + rgb("1e293b"),
  radius: 4pt,
  inset: (x: 10pt, y: 8pt),
  above: 0.55em,
  below: 0.8em,
)[
  #set par(justify: false, first-line-indent: 0em)
  #set text(fill: rgb("e5e7eb"), size: zh(-5))
  #body
]

#callout([文档用途])[
  请注意，当前仅实现了两个recipe，因此目前的合成方法仅为了确保可跑通。

  描述多模态数据合成入口 `SyntheticDataGenerationOperation` 的接口约定。
  此文档内容覆盖合成入口算子、请求参数、recipe 配置、输入数据字段、输出字段、错误码、签名/加密扩展规则和异步回调封装建议。
]

#outline(title: [目录], depth: 2)

#pagebreak()

= 接口概览

== 基本信息

#endpoint([Operation], [`synthetic_data_generation`])

#table(
  columns: (1.1fr, 3fr),
  [项目], [说明],
  [接口名称], [多模态数据合成接口],
  [接口标识], [`synthetic_data_generation`],
  [Python 类], [`operations.generation.SyntheticDataGenerationOperation`],
  [请求方式], [`MultimodalPipeline` 配置调用或 `execute(dataset)` 直接调用],
  [输入对象], [`MultimodalDataset`，逐行包含图像、视频或中间证据字段],
  [响应对象], [`MultimodalDataset`，在原始行上追加合成结果与 provenance 字段],
  [支持 recipe], [`dense_caption`、`video_temporal_qa`],
  [默认 recipe], [`dense_caption`],
)

处理前的 `MultimodalDataset` 单行示例：

#codeblock[
```json
{
  "sample_id": "bridgedata2_robotics_000015",
  "video_path": "/data/wenjt/multi-modal-dataset-vid-ops/bridgedata2_robotics_small12/raw/bridgedata2_episode_000015_clip000.mp4",
  "video_duration_sec": 17.4,
  "video_fps": 5,
  "width": 256,
  "height": 256,
  "source_repo": "nvidia/BridgeData2-Subset-Synthetic-Captions",
  "domain": "robotic_manipulation",
  "task_family": "BridgeData2 robot manipulation clip"
}
```
]

处理后的 `MultimodalDataset` 单行摘要示例：

#codeblock[
```json
{
  "sample_id": "bridgedata2_robotics_000015",
  "video_path": "/data/wenjt/multi-modal-dataset-vid-ops/bridgedata2_robotics_small12/raw/bridgedata2_episode_000015_clip000.mp4",
  "added_fields": {
    "segments": 2,
    "samples": 4,
    "description_units": 9,
    "temporal_structures": 2,
    "scaffold_units": 2,
    "qae_triplets": 2,
    "quality_records": 2
  },
  "caption_examples": {
    "frame": "A robotic arm is positioned above a tray containing scattered black objects and two cylindrical items.",
    "event": "A robotic arm is positioned above a tray containing scattered black objects and two cylindrical items. A robotic arm is positioned over a tray of black objects, ready to perform a task."
  },
  "qae_example": {
    "question": "Where is the robotic arm positioned in relation to the tray containing black objects?",
    "answer": "The robotic arm is above the tray.",
    "question_type": "spatial_relation",
    "grounding_level": "strong_grounded",
    "evidence_frame_indices": [1],
    "evidence_refs": {
      "text": {
        "description_ids": ["desc_000001"]
      },
      "image": {
        "sample_ids": ["smp_000001"],
        "frame_paths": [
          "/data/wenjt/multi-modal-dataset-vid-ops/bridgedata2_robotics_small12/frames_semantic_headtail/366fc36f847dd3db/smp_000001_0.jpg"
        ],
        "selected_frame_indices": [1],
        "selection_policy": "single_strongest_frame_for_non_temporal_question"
      },
      "temporal": {
        "temporal_unit_ids": ["tmp_000001"]
      }
    }
  },
  "quality_scores": {
    "generation_success": 1,
    "materialization_total_scaffold_units": 2,
    "materialization_total_triplets": 2,
    "materialization_llm_materialized_triplets": 2,
    "quality_record_count": 2,
    "quality_keep_rate": 1,
    "quality_drop_rate": 0
  },
  "audit_status": "generated_with_real_qwen3vl2b_evidence_aware_plan",
  "recipe": "video_temporal_qa",
  "schema_version": "synthetic-video-temporal-qa-v4",
  "generator_model": "Qwen3-VL-2B-Instruct"
}
```
]


== 说明

`synthetic_data_generation` 是当前多模态数据合成的统一入口。
调用方通过 `recipe` 选择合成方法，通过 `recipe_config` 下发 recipe 参数。
接口不会替换原始`MultimodalDataset`的数据行，而是在输入样本上追加 caption、QAE、quality、audit 和 provenance 等字段，便于后续训练、筛选、审计和导出。

#callout([调用], fill: warn-bg, tone: warn)[
  当前接口是本地 pipeline operation，不是已经暴露的 HTTP 服务。
  // 下文中的签名、加密和回调规则用于后续 HTTP/RPC 服务化封装；本地直接调用时默认不启用网络签名和回调。
]

= 请求参数

== 合成算子的通用参数

#table(
  columns: (2fr, 1fr, 0.65fr, 1.85fr, 2.4fr),
  [参数名], [参数类型], [是否必填], [默认值/示例], [参数含义],
  [`recipe`], [`string`], [#required(false)], [`dense_caption`], [合成配方。支持 `dense_caption`、`video_temporal_qa`],
  [`recipe_config`], [`object`], [#required(false)], [`{}`], [recipe 专属配置，支持按步骤分组传参],
  [`input_key`], [`string`], [#required(false)], [`image_path`], [通用输入字段名。图像 caption 默认读取 `image_path`，并回退到 `image`],
  [`output_key`], [`string`], [#required(false)], [`dense_caption`], [通用输出字段名。主要用于 `dense_caption`],
  [`schema_version`], [`string`], [#required(false)], [`synthetic-data-v1`], [合成样本 schema 版本],
  [`generator_model`], [`string`], [#required(false)], [`Qwen2.5-VL-7B-Instruct`], [生成模型名；未提供时由 recipe 或模型路径推断],
  [`prompt_version`], [`string`], [#required(false)], [`v1`], [生成 prompt 版本],
  [`provenance_key`], [`string`], [#required(false)], [`provenance`], [写入 provenance 的字段名],
  [`quality_scores_key`], [`string`], [#required(false)], [`quality_scores`], [写入质量摘要的字段名],
  [`evidence_refs_key`], [`string`], [#required(false)], [`evidence_refs`], [写入聚合证据引用的字段名],
  [`audit_status_key`], [`string`], [#required(false)], [`audit_status`], [写入自动审计状态的字段名],
  [`on_error`], [`string`], [#required(false)], [`raise`], [错误处理策略。支持 `raise`、`mark_failed`],
  [`max_retries`], [`integer`], [#required(false)], [`0`], [注入式生成函数的最大重试次数],
)

== 本地模型与设备参数

#table(
  columns: (2fr, 0.9fr, 0.85fr, 1.55fr, 2fr),
  [参数名], [参数类型], [是否必填], [默认值/示例], [参数含义],
  [`use_local_vlm_client`], [`boolean`], [#required(false)], [`false`], [是否使用本地 Qwen VLM client 生成/判别],
  [`vlm_model_path`], [`string`], [#required(false)], [`/data/llm_models/Qwen2.5-VL-7B-Instruct`], [本地 VLM 模型路径或可解析模型名],
  [`local_model_roots`], [`array`], [#required(false)], [`["/data/llm_models"]`], [本地模型搜索根目录],
  [`vlm_local_files_only`], [`boolean`], [#required(false)], [`true`], [是否只读取本地模型文件],
  [`vlm_device_preference`], [`string`], [#required(false)], [`auto`], [设备选择。`auto` 的优先级是 NPU、CUDA、CPU],
  [`vlm_device_map`], [`string`], [#required(false)], [`auto`], [模型加载 device map],
  [`vlm_torch_dtype`], [`string`], [#required(false)], [`auto`], [模型 dtype],
  [`vlm_min_pixels`], [`integer`], [#required(false)], [`50176`], [VLM 输入图片最小像素预算],
  [`vlm_max_pixels`], [`integer`], [#required(false)], [`409600`], [VLM 输入图片最大像素预算],
  [`vlm_max_new_tokens`], [`integer`], [#required(false)], [`256`], [VLM 单次生成最大 token 数],
  [`ray_num_gpus`], [`number`], [#required(false)], [`1`], [Ray GPU 资源声明],
  [`ray_num_npus`], [`number`], [#required(false)], [`1`], [Ray NPU 资源声明；NPU auto 时可默认 1],
)

== dense_caption recipe 参数

#table(
  columns: (1.8fr, 0.9fr, 0.65fr, 1.55fr, 2.4fr),
  [参数名], [参数类型], [是否必填], [默认值/示例], [参数含义],
  [`recipe`], [`string`], [#required(true)], [`dense_caption`], [选择图像 dense caption 合成],
  [`image_key`], [`string`], [#required(false)], [`image_path`], [图像路径字段],
  [`output_key`], [`string`], [#required(false)], [`dense_caption`], [dense caption 输出字段],
  [`caption_key`], [`string`], [#required(false)], [`caption`], [同步填充的普通 caption 字段],
  [`captioner`], [`callable`], [#required(false)], [`None`], [注入式 captioner。未传入时复用 `ImageCaptioningOperation`],
  [`model_path`], [`string`], [#required(false)], [`Salesforce/blip-image-captioning-base`], [caption 模型路径或模型名],
  [`model_type`], [`string`], [#required(false)], [`blip`], [图像 caption 模型类型],
  [`device_preference`], [`string`], [#required(false)], [`auto`], [caption 模型设备选择],
  [`prompt_text`], [`string`], [#required(false)], [`Describe the image.`], [caption prompt],
  [`fallback_image_keys`], [`array`], [#required(false)], [`["image_path", "image"]`], [主图像字段不存在时的回退字段],
)

== video_temporal_qa recipe 参数

#table(
  columns: (2.2fr, 0.9fr, 0.65fr, 1.95fr, 2fr),
  [参数名], [参数类型], [是否必填], [默认值/示例], [参数含义],
  [`recipe`], [`string`], [#required(true)], [`video_temporal_qa`], [选择视频时序 QA 合成],
  [`video_key`], [`string`], [#required(false)], [`video_path`], [原始视频路径字段],
  [`prepare_enabled`], [`boolean`], [#required(false)], [`true`], [是否自动补齐划分、采样、描述、时序结构和 scaffold],
  [`partition_params`], [`object`], [#required(false)], [`{"FIXED"}`], [视频切分参数],
  [`sampling_params`], [`object`], [#required(false)], [`{CENTER"}`], [采样参数],
  [`description_params`], [`object`], [#required(false)], [`{[frame,event]}`], [多粒度描述参数],
  [`temporal_params`], [`object`], [#required(false)], [`{EVENT_WINDOW"}`], [时间结构抽取参数],
  [`scaffold_params`], [`object`], [#required(false)], [`{NARRATION_CHUNK"}`], [scaffold 构造参数],
  [`materialization_params`], [`object`], [#required(false)], [`{JOINT_SYNTHESIS"}`], [QAE 物化参数],
  [`revision_params`], [`object`], [#required(false)], [`{FIELD_ALIGN"}`], [一致性修订参数],
  [`quality_params`], [`object`], [#required(false)], [`{RULE_FILTER"}`], [质量筛选参数],
)

== question planning 参数

#table(
  columns: (2fr, 0.9fr, 0.65fr, 1.3fr, 2.2fr),
  [参数名], [参数类型], [是否必填], [默认值/示例], [参数含义],
  [`question_plan_profile`], [`string`], [#required(false)], [`generic`], [问题规划 profile。支持 `generic`、`robotics`、`traffic`、`document_chart`],
  [`question_plans`], [`array`], [#required(false)], [`null`], [内联覆盖 question plans],
  [`config_path`], [`string`], [#required(false)], [`profiles/robotics.json`], [外部 JSON/YAML question plan 配置路径],
  [`config`], [`object|string`], [#required(false)], [`{...}`], [内联 JSON/YAML 配置],
  [`generic_question_pre`], [`array`], [#required(false)], [`null`], [用于识别泛化问题的前缀列表],
)

= 输入数据字段

== dense_caption 输入字段

#table(
  columns: (1.3fr, 0.85fr, 0.65fr, 3.2fr),
  [字段名], [字段类型], [是否必填], [字段含义],
  [`image_path`], [`string`], [#required(true)], [图像文件路径。可通过 `input_key` 或 `image_key` 改名],
  [`image`], [`object|string`], [#required(false)], [图像对象或回退图像字段],
  [`sample_id`], [`string`], [#required(false)], [样本 ID，用于 provenance],
  [`source_id`], [`string`], [#required(false)], [源数据 ID，用于 provenance],
)

== video_temporal_qa 输入字段

#table(
  columns: (1.65fr, 0.85fr, 0.85fr, 2.4fr),
  [字段名], [字段类型], [是否必填], [字段含义],
  [`video_path`], [`string`], [#required(true)], [原始视频路径。可通过 `video_key` 改名],
  [`scaffold_units`], [`array`], [#required(false)], [若已存在，则可跳过 raw video prepare，直接进入 QAE 生成],
  [`segments`], [`array`], [#required(false)], [视频切分结果],
  [`samples`], [`array`], [#required(false)], [采样帧与采样时间信息],
  [`description_units`], [`array`], [#required(false)], [帧级、事件级、片段级、全局上下文级描述],
  [`temporal_structures`], [`array`], [#required(false)], [时间结构、事件链或时间窗口],
  [`text_signals`], [`array`], [#required(false)], [OCR、字幕或外部文本信号],
  [`semantic_embeddings`], [`array`], [#required(false)], [语义切分可选特征],
)

= 请求示例

== dense_caption pipeline 配置

#codeblock[
```json
{
  "type": "synthetic_data_generation",
  "params": {
    "recipe": "dense_caption",
    "input_key": "image_path",
    "output_key": "dense_caption",
    "schema_version": "synthetic-data-v1",
    "generator_prompt_version": "caption-v1",
    "model_path": "Salesforce/blip-image-captioning-base",
    "device_preference": "auto",
    "on_error": "mark_failed"
  }
}
```
]

== video_temporal_qa pipeline 配置

#codeblock[
```json
{
  "type": "synthetic_data_generation",
  "params": {
    "recipe": "video_temporal_qa",
    "schema_version": "synthetic-data-v1",
    "generator_prompt_version": "video-qae-v1",
    "use_local_vlm_client": true,
    "vlm_model_path": "/data/llm_models/Qwen2.5-VL-7B-Instruct",
    "vlm_device_preference": "auto",
    "ray_num_npus": 1,
    "question_plan_profile": "robotics",
    "recipe_config": {
      "raw_video_prepare": {
        "video_key": "video_path",
        "partition_params": {
          "partition_mode": "SEMANTIC",
          "chunk_duration_sec": 5.0
        },
        "sampling_params": {
          "sampling_mode": "HEAD_TAIL",
          "save_sample_frames": true
        },
        "description_params": {
          "description_modes": [
            "FRAME_DESCRIPTION",
            "EVENT_DESCRIPTION",
            "SEGMENT_DESCRIPTION",
            "CONTEXT_DESCRIPTION"
          ]
        }
      },
      "materialization_params": {
        "materialization_mode": "JOINT_SYNTHESIS",
        "max_evidence_images": 3
      },
      "revision_params": {
        "revision_mode": "FIELD_ALIGN"
      },
      "quality_params": {
        "quality_mode": "RULE_FILTER"
      }
    }
  }
}
```
]

== Python 调用示例

#codeblock[
```python
from multimodal_data_processor.operations.generation import SyntheticDataGenerationOperation

operation = SyntheticDataGenerationOperation({
    "recipe": "video_temporal_qa",
    "use_local_vlm_client": True,
    "vlm_model_path": "/data/llm_models/Qwen2.5-VL-7B-Instruct",
    "vlm_device_preference": "auto",
    "question_plan_profile": "robotics",
})

output_dataset = operation.execute(input_dataset)
```
]

= 响应参数

== 通用输出字段

#table(
  columns: (1.35fr, 0.85fr, 0.65fr, 3fr),
  [字段名], [字段类型], [是否返回], [字段含义],
  [`recipe`], [`string`], [#required(true)], [实际执行的 recipe],
  [`schema_version`], [`string`], [#required(true)], [合成样本 schema 版本],
  [`generator_model`], [`string|null`], [#required(true)], [生成模型名或模型路径],
  [`prompt_version`], [`string`], [#required(true)], [prompt 版本],
  [`evidence_refs`], [`object|array`], [#required(true)], [聚合证据引用],
  [`quality_scores`], [`object`], [#required(true)], [质量摘要，例如 `generation_success`、`quality_keep_rate`],
  [`audit_status`], [`string`], [#required(true)], [`auto_pass` 或 `auto_fail`],
  [`provenance`], [`object`], [#required(true)], [来源、模型、证据、质量和审计信息],
)

== dense_caption 输出字段

#table(
  columns: (1.3fr, 0.85fr, 0.65fr, 3.2fr),
  [字段名], [字段类型], [是否必返], [字段含义],
  [`dense_caption`], [`string`], [#required(true)], [图像密集描述输出],
  [`caption`], [`string`], [#required(false)], [同步填充的普通 caption 字段],
  [`model_path`], [`string`], [#required(false)], [解析后的本地模型路径],
  [`generation_error`], [`string`], [#required(false)], [`on_error=mark_failed` 时的错误信息],
)

== video_temporal_qa 输出字段

#table(
  columns: (2fr, 0.85fr, 0.85fr, 3fr),
  [字段名], [字段类型], [是否必返], [字段含义],
  [`segments`], [`array`], [#required(false)], [视频切分结果],
  [`samples`], [`array`], [#required(false)], [采样帧结果],
  [`description_units`], [`array`], [#required(false)], [多粒度 caption 单元],
  [`temporal_structures`], [`array`], [#required(false)], [时间结构结果],
  [`scaffold_units`], [`array`], [#required(true)], [QAE 生成脚手架],
  [`qae_triplets`], [`array`], [#required(true)], [生成的 QAE 三元组],
  [`revisions`], [`array`], [#required(false)], [一致性修订记录],
  [`quality_records`], [`array`], [#required(false)], [质量筛选记录],
  [`materialization_metrics`], [`object`], [#required(false)], [QAE 物化统计],
  [`quality_metrics`], [`object`], [#required(false)], [质量筛选统计],
)

= 响应示例

== dense_caption 输出行示例



#table(
  columns: (1fr, 2fr),
  [普通 caption], [dense caption],
  [
    #text(weight: "bold", fill: ink)[一句整体描述]
    #linebreak()
    A black robotic arm hovers over a white tray containing scattered black spheres and a stack of white cylindrical objects.
    #v(0.45em)
    #text(fill: muted)[特点：只给出主体、托盘和物体的概括描述，适合做兼容字段或快速检索。]
  ],
  [
    #text(weight: "bold", fill: ink)[结构化细粒度描述]
    #linebreak()
    #text(weight: "bold")[summary：] A robotic arm is positioned over a white tray containing black beads and a white cylindrical object, with a wooden table and office furniture in the background.
    #linebreak()
    #text(weight: "bold")[scene：] 室内机器人任务场景；木桌、蓝色椅子、墙面插座；俯视视角；画面清晰。
    #linebreak()
    #text(weight: "bold")[objects：] 6 个对象：`robotic arm`、`white tray`、`black beads`、`white cylindrical object`、`wooden table`、`blue chair`。
    #linebreak()
    #text(weight: "bold")[relations/actions：] 4 条空间/承载关系，1 条动作状态；机械臂悬停或准备与托盘交互，当前未抓取物体。
    #v(0.45em)
    #text(fill: muted)[特点：输出可追踪的对象、属性、空间关系和动作状态，可直接服务 grounding、筛选和后续 QA 合成。]
  ],
)

我们在此处考虑了两种 caption 模式，普通 caption 用于帧内容的简单描述， dense caption 则用于结构化、多层级地描述这一帧，为后续多样 QA 提供语料细节。


== video_temporal_qa 输出行示例

#codeblock[
```json
{
  "sample_id": "video-0001",
  "video_path": "/data/videos/robot_pick.mp4",
  "description_units": [
    {
      "description_id": "desc-0001",
      "description_mode": "FRAME_DESCRIPTION",
      "granularity": "frame",
      "description_text": "The gripper is open above the tray."
    }
  ],
  "qae_triplets": [
    {
      "triplet_id": "qae-0001",
      "question": "What is the gripper doing above the tray?",
      "answer": "The gripper is open above the tray.",
      "question_type": "visible_action",
      "triplet_type": "single_hop",
      "grounding_level": "strong_grounded",
      "evidence_frame_indices": [1],
      "evidence_refs": {
        "image": ["frames/video-0001/smp_000001.jpg"],
        "description": ["desc-0001"]
      }
    }
  ],
  "quality_records": [
    {
      "target_triplet_id": "qae-0001",
      "decision": "keep"
    }
  ],
  "recipe": "video_temporal_qa",
  "schema_version": "synthetic-data-v1",
  "generator_model": "/data/llm_models/Qwen2.5-VL-7B-Instruct",
  "quality_scores": {
    "generation_success": 1.0,
    "quality_record_count": 1,
    "quality_keep_rate": 1.0
  },
  "audit_status": "auto_pass"
}
```
]

= 接入检查

#table(
  columns: (0.7fr, 3.8fr),
  [状态], [检查项],
  [#required(true)], [确认 `recipe` 是否为 `dense_caption` 或 `video_temporal_qa`],
  [#required(true)], [确认输入样本包含 `image_path` 或 `video_path` 等必要字段],
  [#required(true)], [需要视频 QA 时，确认已配置本地 VLM、LLM 或可用的 materializer],
  [#required(true)], [需要多粒度 caption 时，确认 `description_modes` 包含四个模式],
  [#required(true)], [需要证据精确 grounding 时，确认 `max_evidence_images` 和 `question_plan_profile` 设置合理],
)

#callout([结论])[
  多模态数据合成接口的核心是 `recipe + recipe_config + MultimodalDataset`。
  `dense_caption` 负责图像描述合成；`video_temporal_qa` 负责从视频准备、多粒度 caption、时间结构、scaffold、QAE 物化、修订到质量筛选的完整闭环。
]

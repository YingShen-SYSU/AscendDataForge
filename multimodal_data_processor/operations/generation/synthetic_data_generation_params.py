from __future__ import annotations

SUPPORTED_RECIPES = {
    "dense_caption",
    "inaturalist_image_qa",
    "knowledge_reasoning_vqa",
    "videoespresso_reasoning_qa",
    "video_temporal_qa",
}

COMMON_LLM_PARAM_KEYS = (
    "llm_config_path",
    "llm_base_url",
    "llm_api_key",
    "llm_model",
    "temperature",
    "use_llm_client",
    "require_llm_client",
)

LOCAL_VLM_PARAM_KEYS = (
    "use_local_vlm_client",
    "vlm_model_path",
    "local_model_roots",
    "vlm_local_files_only",
    "vlm_device_preference",
    "vlm_device_map",
    "vlm_torch_dtype",
    "vlm_min_pixels",
    "vlm_max_pixels",
    "vlm_max_new_tokens",
    "max_evidence_images",
    "ray_num_gpus",
    "ray_num_npus",
)

QUESTION_PLAN_PARAM_KEYS = (
    "question_plan_profile",
    "question_plans",
    "question_plan_config_path",
    "question_plan_config",
    "generic_question_prefixes",
)

DENSE_CAPTION_OPERATION_PARAM_KEYS = (
    "model_path",
    "model_type",
    "device_preference",
    "prompt_text",
    "max_new_tokens",
    "local_model_roots",
    "local_files_only",
    "fallback_image_keys",
)

VIDEO_DESCRIPTION_PARAM_KEYS = (
    "model_name",
    "model_path",
    "local_model_roots",
    "local_files_only",
    "max_new_tokens",
    "frame_path_key",
    "device_preference",
    "vlm_model_path",
    "vlm_local_files_only",
    "vlm_device_preference",
    "vlm_device_map",
    "vlm_torch_dtype",
    "vlm_min_pixels",
    "vlm_max_pixels",
    "vlm_max_new_tokens",
)

DEFAULT_DENSE_CAPTION_FALLBACK_IMAGE_KEYS = ("image_path", "image")

VIDEO_DESCRIPTION_MODES = (
    "FRAME_DESCRIPTION",
    "EVENT_DESCRIPTION",
    "SEGMENT_DESCRIPTION",
    "CONTEXT_DESCRIPTION",
)
PRE_TEMPORAL_VIDEO_DESCRIPTION_MODES = {"FRAME_DESCRIPTION", "SEGMENT_DESCRIPTION"}

SYNTHETIC_DATA_GENERATION_PARAMS_SCHEMA = {
    "category": "generation",
    "description": "按 recipe 生成合成多模态训练样本，并写入可追踪 provenance",
    "params": {
        "recipe": {
            "type": "string",
            "required": False,
            "default": "dense_caption",
            "description": "合成配方：dense_caption、video_temporal_qa、videoespresso_reasoning_qa、knowledge_reasoning_vqa、inaturalist_image_qa",
        },
        "recipe_config": {
            "type": "object",
            "required": False,
            "default": {},
            "description": "recipe 专属配置。支持 dense_caption、materialization_params、revision_params、quality_params 等分组。",
        },
        "input_key": {
            "type": "string",
            "required": False,
            "default": None,
            "description": "通用输入字段名；dense_caption 默认 image_path，并回退到 image。",
        },
        "output_key": {
            "type": "string",
            "required": False,
            "default": None,
            "description": "通用输出字段名；dense_caption 默认写入结构化 dense_caption。",
        },
        "schema_version": {
            "type": "string",
            "required": False,
            "default": "synthetic-data-v1",
            "description": "合成样本 schema 版本。",
        },
        "generator_model": {
            "type": "string",
            "required": False,
            "default": None,
            "description": "生成模型名；未提供时按 recipe 配置推断。",
        },
        "generator_prompt_version": {
            "type": "string",
            "required": False,
            "default": "v1",
            "description": "生成 prompt 版本。",
        },
        "vlm_device_preference": {
            "type": "string",
            "required": False,
            "default": "auto",
            "description": "本地 VLM 设备选择：auto(NPU>CUDA>CPU)、npu、npu:0、cuda、cuda:0、cpu。",
        },
        "ray_num_npus": {
            "type": "number",
            "required": False,
            "default": None,
            "description": "Ray 本地 VLM 任务请求的 NPU 数量；NPU auto 时默认 1。",
        },
        "provenance_key": {
            "type": "string",
            "required": False,
            "default": "provenance",
            "description": "provenance 字段名。",
        },
        "quality_scores_key": {
            "type": "string",
            "required": False,
            "default": "quality_scores",
            "description": "质量分字段名。",
        },
        "evidence_refs_key": {
            "type": "string",
            "required": False,
            "default": "evidence_refs",
            "description": "聚合 evidence refs 字段名。",
        },
        "audit_status_key": {
            "type": "string",
            "required": False,
            "default": "audit_status",
            "description": "自动审计状态字段名。",
        },
        "filter_versions": {
            "type": "array",
            "required": False,
            "default": [],
            "description": "参与生成或筛选的过滤器版本列表。",
        },
        "intended_split": {
            "type": "string",
            "required": False,
            "default": None,
            "description": "建议进入的训练阶段：pretrain、sft、preference、eval 等。",
        },
        "on_error": {
            "type": "string",
            "required": False,
            "default": "raise",
            "description": "行级错误处理策略：raise 或 mark_failed。",
        },
        "max_retries": {
            "type": "integer",
            "required": False,
            "default": 0,
            "description": "注入式生成函数的最大重试次数。",
        },
    },
    "example": {
        "recipe": "videoespresso_reasoning_qa",
        "recipe_config": {
            "raw_video_prepare": {
                "partition_params": {"partition_mode": "FIXED", "chunk_duration_sec": 5.0},
                "sampling_params": {"sampling_mode": "UNIFORM", "target_fps": 2.0},
                "description_params": {
                    "model_name": "local_qwen_vlm",
                    "vlm_model_path": "/data/llm_models/Qwen3-VL-4B-Instruct",
                },
                "caption_group_construction_params": {
                    "caption_embedding_model_path": "/data/wenjt/vid-ops/model/bge-m3",
                    "embedding_device_preference": "cpu",
                    "caption_group_size": 6,
                },
            },
            "qa_generation_filtering_enabled": True,
            "qa_generation_filtering_params": {
                "llm_config_path": "/data/wenjt/vid-ops/config/deepseek_v4_flash.env",
                "qa_per_caption_group": 1,
                "qa_candidate_multiplier": 2,
            },
            "multimodal_cot_evidence_annotation_enabled": True,
            "multimodal_cot_evidence_annotation_params": {
                "llm_config_path": "/data/wenjt/vid-ops/config/deepseek_v4_flash.env",
                "grounding_dino_model_path": "/data/wenjt/vid-ops/model/grounding-dino-base",
                "clip_model_path": "/data/wenjt/vid-ops/model/clip-vit-base-patch32",
                "temporal_embedding_model_path": "/data/wenjt/vid-ops/model/bge-m3",
                "require_all_source_frames_in_cot": True,
            },
            "quality_scoring_enabled": False,
            "quality_scoring_params": {
                "input_stage": "auto",
                "caption_copy_threshold": 0.86,
                "clip_min_score": 0.2,
                "temporal_min_score": 0.45,
            },
        },
    },
}

"""
操作参数 Schema 注册表

所有 44 个已注册操作的参数描述、状态和示例。

status 字段含义：
  "implemented" - 已完整实现，可直接使用
  "stub"        - 框架已注册，但 execute() 抛出 NotImplementedError，暂不可用
  "special"     - 需要通过 Python API 特殊处理，不支持纯配置驱动

──────────────────────────────────────────────────────────────────
新算子接入流程（开发者指南）
──────────────────────────────────────────────────────────────────
当一个算子从 stub 变为真正实现时，skills 层有两种方式自动感知：

  方式 A（推荐）：在算子类中声明 PARAMS_SCHEMA 类变量
  ──────────────────────────────────────────────────────
  在操作类内部定义：

      class MyOperation(MappingOperation):
          PARAMS_SCHEMA = {
              "category":    "mapping",
              "description": "做某件事",
              "params": {
                  "my_field": {
                      "type":        "string",
                      "required":    True,
                      "description": "输入字段名",
                  },
              },
              "example": {"my_field": "text"},
          }
          def execute(self, dataset): ...

  然后调用 refresh_from_registry() 或重启进程，skills 层
  即可通过 get_schema(name) 自动读到该 schema，无需修改
  schema_extractor.py。

  方式 B：直接在 OPERATION_SCHEMAS 中更新条目
  ─────────────────────────────────────────────
  找到对应条目，将 "status" 改为 "implemented"，补全 "params"。
  适合需要写详细说明但不想改动算子源文件的情况。

  优先级规则：OPERATION_SCHEMAS 手工条目 > PARAMS_SCHEMA 类变量 > 动态推断
──────────────────────────────────────────────────────────────────
"""

from typing import Any, Dict, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# 操作 Schema 注册表（按 category 分组）
# ─────────────────────────────────────────────────────────────────────────────

OPERATION_SCHEMAS: Dict[str, Dict[str, Any]] = {

    # =========================================================================
    # LOADING
    # =========================================================================
    "text_loading": {
        "category": "loading",
        "description": "从本地路径加载文本数据，支持 .txt / .json / .jsonl / .csv",
        "status": "implemented",
        "params": {
            "data_paths": {
                "type": "array",
                "items": {"type": "string"},
                "required": True,
                "description": "文本文件路径列表，支持 .txt .json .jsonl .csv",
            },
        },
        "example": {"data_paths": ["./data/sample.json"]},
    },
    "image_loading": {
        "category": "loading",
        "description": "从本地路径加载图像数据，支持 .jpg / .png / .bmp / .tiff / .webp / .gif / .svg",
        "status": "implemented",
        "params": {
            "data_paths": {
                "type": "array",
                "items": {"type": "string"},
                "required": True,
                "description": "图像文件路径列表",
            },
        },
        "example": {"data_paths": ["./data/images/"]},
    },
    "video_loading": {
        "category": "loading",
        "description": "从本地路径加载视频数据，支持 .mp4 / .avi / .mov / .mkv / .webm 等",
        "status": "implemented",
        "params": {
            "data_paths": {
                "type": "array",
                "items": {"type": "string"},
                "required": True,
                "description": "视频文件路径列表",
            },
        },
        "example": {"data_paths": ["./data/videos/"]},
    },
    "audio_loading": {
        "category": "loading",
        "description": "从本地路径加载音频数据，支持 .mp3 / .wav / .aac / .flac / .ogg 等",
        "status": "implemented",
        "params": {
            "data_paths": {
                "type": "array",
                "items": {"type": "string"},
                "required": True,
                "description": "音频文件路径列表",
            },
        },
        "example": {"data_paths": ["./data/audios/"]},
    },
    "multimodal_loading": {
        "category": "loading",
        "description": "加载多模态数据，自动检测文件类型或按指定模态过滤",
        "status": "implemented",
        "params": {
            "data_paths": {
                "type": "array",
                "items": {"type": "string"},
                "required": True,
                "description": "数据文件路径列表",
            },
            "modalities": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["text", "image", "audio", "video"],
                },
                "required": False,
                "description": "指定要加载的模态类型；为空则自动检测",
            },
        },
        "example": {
            "data_paths": ["./data/sample.json"],
            "modalities": ["text"],
        },
    },

    # =========================================================================
    # SAVING
    # =========================================================================
    "text_saving": {
        "category": "saving",
        "description": "将文本数据集保存到指定路径",
        "status": "implemented",
        "params": {
            "output_path": {
                "type": "string",
                "required": True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type": "string",
                "required": False,
                "enum": ["json", "jsonl", "csv", "parquet"],
                "default": "json",
                "description": "输出格式",
            },
        },
        "example": {"output_path": "./data/output", "format": "json"},
    },
    "image_saving": {
        "category": "saving",
        "description": "将图像数据集保存到指定路径",
        "status": "implemented",
        "params": {
            "output_path": {
                "type": "string",
                "required": True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type": "string",
                "required": False,
                "default": "parquet",
                "description": "输出格式（图像通常用 parquet）",
            },
        },
        "example": {"output_path": "./data/output_images"},
    },
    "video_saving": {
        "category": "saving",
        "description": "将视频数据集保存到指定路径",
        "status": "implemented",
        "params": {
            "output_path": {
                "type": "string",
                "required": True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type": "string",
                "required": False,
                "description": "输出格式",
            },
        },
        "example": {"output_path": "./data/output_videos"},
    },
    "audio_saving": {
        "category": "saving",
        "description": "将音频数据集保存到指定路径",
        "status": "implemented",
        "params": {
            "output_path": {
                "type": "string",
                "required": True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type": "string",
                "required": False,
                "description": "输出格式",
            },
        },
        "example": {"output_path": "./data/output_audios"},
    },
    "multimodal_saving": {
        "category": "saving",
        "description": "将多模态数据集保存到指定路径",
        "status": "implemented",
        "params": {
            "output_path": {
                "type": "string",
                "required": True,
                "description": "输出文件或目录路径",
            },
            "format": {
                "type": "string",
                "required": False,
                "description": "输出格式（json / parquet / csv 等）",
            },
        },
        "example": {"output_path": "./data/processed", "format": "json"},
    },

    # =========================================================================
    # CLEANING
    # =========================================================================
    "invalid_data_removal": {
        "category": "cleaning",
        "description": "移除无效数据记录（null 值、空字段、格式错误等）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "corrupted_data_fix": {
        "category": "cleaning",
        "description": "修复损坏的数据记录",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "format_standardization": {
        "category": "cleaning",
        "description": "标准化数据格式（统一字段命名、类型转换等）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # FILTERING
    # =========================================================================
    "quality_based_filter": {
        "category": "filtering",
        "description": "基于质量分数字段过滤数据，保留分数不低于阈值的记录",
        "status": "implemented",
        "params": {
            "quality_threshold": {
                "type": "number",
                "required": False,
                "default": 0.5,
                "description": "最低质量阈值（0.0~1.0），低于该值的记录将被过滤",
            },
            "quality_column": {
                "type": "string",
                "required": False,
                "default": "quality",
                "description": "数据集中存储质量分数的字段名",
            },
        },
        "example": {"quality_threshold": 0.8, "quality_column": "quality_score"},
    },
    "model_based_filter": {
        "category": "filtering",
        "description": "使用模型对数据进行智能过滤（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "rule_based_filter": {
        "category": "filtering",
        "description": "基于预定义规则过滤数据（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # AUGMENTATION
    # =========================================================================
    "text_augmentation": {
        "category": "augmentation",
        "description": "文本数据增强（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "image_augmentation": {
        "category": "augmentation",
        "description": "图像数据增强（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "audio_augmentation": {
        "category": "augmentation",
        "description": "音频数据增强（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "video_augmentation": {
        "category": "augmentation",
        "description": "视频数据增强（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # FORMATTING
    # =========================================================================
    "uniform_format_conversion": {
        "category": "formatting",
        "description": "统一格式转换（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "schema_alignment": {
        "category": "formatting",
        "description": "模式对齐，将多来源数据统一到相同字段结构（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "multi_source_normalization": {
        "category": "formatting",
        "description": "多源数据规范化（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # DEDUPLICATION
    # =========================================================================
    "exact_duplicate_removal": {
        "category": "deduplication",
        "description": "精确去重，移除完全相同的数据记录（调用 Ray Dataset.distinct()）",
        "status": "implemented",
        "params": {},
        "example": {},
    },
    "similarity_based_dedup": {
        "category": "deduplication",
        "description": "基于向量相似度去重（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "fuzzy_matching_dedup": {
        "category": "deduplication",
        "description": "模糊匹配去重（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # GENERATION
    # =========================================================================
    "synthetic_data_generation": {
        "category": "generation",
        "description": "合成数据生成（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "data_expansion": {
        "category": "generation",
        "description": "数据扩展（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "cross_modal_generation": {
        "category": "generation",
        "description": "跨模态数据生成，例如根据图像生成描述文本（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # SELECTION
    # =========================================================================
    "feature_based_selection": {
        "category": "selection",
        "description": "基于特征的数据子集选择（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "semantic_similarity_selection": {
        "category": "selection",
        "description": "基于语义相似度的数据选择（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "metadata_based_selection": {
        "category": "selection",
        "description": "基于元数据字段的数据选择（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # AGGREGATION
    # =========================================================================
    "nested_aggregation": {
        "category": "aggregation",
        "description": "嵌套聚合操作（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "entity_attribute_aggregation": {
        "category": "aggregation",
        "description": "实体属性聚合（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "meta_tags_aggregation": {
        "category": "aggregation",
        "description": "元标签聚合（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # GROUPING
    # =========================================================================
    "key_value_grouping": {
        "category": "grouping",
        "description": "按键值对分组（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "naive_grouping": {
        "category": "grouping",
        "description": "简单分组操作（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "naive_reverse_grouping": {
        "category": "grouping",
        "description": "反向分组，将分组数据展开为扁平记录（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },

    # =========================================================================
    # MAPPING
    # =========================================================================
    "text_chunk_mapping": {
        "category": "mapping",
        "description": "将长文本切分为多个块（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "remove_header_mapping": {
        "category": "mapping",
        "description": "移除文本头部信息（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "punctuation_normalization_mapping": {
        "category": "mapping",
        "description": "标点符号规范化映射（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "whitespace_normalization_mapping": {
        "category": "mapping",
        "description": "空白字符规范化映射（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "token_count_mapping": {
        "category": "mapping",
        "description": (
            "统计文本字段的 token 数量，结果写入新字段。"
            "支持 whitespace / char / tiktoken / huggingface 四种分词方式"
        ),
        "status": "implemented",
        "params": {
            "text_field": {
                "type": "string",
                "required": False,
                "default": "text",
                "description": "待统计的文本字段名",
            },
            "token_count_field": {
                "type": "string",
                "required": False,
                "default": "token_count",
                "description": "token 数量写入的目标字段名",
            },
            "char_count_field": {
                "type": ["string", "null"],
                "required": False,
                "default": None,
                "description": "字符数写入的目标字段名；为 null 时不写入字符数",
            },
            "tokenizer": {
                "type": "string",
                "required": False,
                "enum": ["whitespace", "char", "tiktoken", "huggingface"],
                "default": "whitespace",
                "description": (
                    "分词方式：whitespace（按空白字符分割，默认）/ "
                    "char（按字符计数，适合中文）/ "
                    "tiktoken（OpenAI BPE，需安装 tiktoken）/ "
                    "huggingface（HF tokenizer，需安装 transformers）"
                ),
            },
            "model_name": {
                "type": "string",
                "required": False,
                "default": "cl100k_base",
                "description": (
                    "tokenizer=tiktoken 时：编码名称，如 cl100k_base（GPT-4）/ p50k_base（GPT-3）；"
                    "tokenizer=huggingface 时：模型名称，如 bert-base-chinese"
                ),
            },
            "print_stats": {
                "type": "boolean",
                "required": False,
                "default": True,
                "description": "是否在执行后打印 token / 字符数聚合统计信息",
            },
        },
        "example": {
            "text_field": "content",
            "token_count_field": "token_count",
            "char_count_field": "char_count",
            "tokenizer": "whitespace",
            "print_stats": True,
        },
    },

    # =========================================================================
    # COMMON
    # =========================================================================
    "helper_function": {
        "category": "common",
        "description": "辅助函数操作（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "special_characters": {
        "category": "common",
        "description": "特殊字符处理（暂未实现）",
        "status": "stub",
        "params": {},
        "example": {},
    },
    "fusion": {
        "category": "common",
        "description": (
            "融合操作：将多个操作合并为一个原子操作以减少中间传输开销。"
            "注意：此操作需通过 Python API 传入 Operation 实例列表，不支持纯字符串配置"
        ),
        "status": "special",
        "params": {},
        "example": {},
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 便捷查询函数
# ─────────────────────────────────────────────────────────────────────────────

ALL_CATEGORIES = [
    "loading", "saving", "cleaning", "filtering",
    "augmentation", "formatting", "deduplication",
    "generation", "selection", "aggregation",
    "grouping", "mapping", "common",
]


def get_schema(name: str) -> Optional[Dict[str, Any]]:
    """获取指定操作的 schema，不存在时返回 None"""
    return OPERATION_SCHEMAS.get(name)


def list_by_category(category: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    返回操作列表（每项为精简视图）。

    Args:
        category: 可选，按分类过滤（loading / saving / cleaning / ...）

    Returns:
        list of { name, category, description, status }
    """
    results = []
    for name, schema in OPERATION_SCHEMAS.items():
        if category and schema["category"] != category:
            continue
        results.append(
            {
                "name": name,
                "category": schema["category"],
                "description": schema["description"],
                "status": schema["status"],
            }
        )
    return results


def get_implemented_operations() -> List[str]:
    """返回所有 status=implemented 的操作名称列表"""
    return [
        name
        for name, schema in OPERATION_SCHEMAS.items()
        if schema["status"] == "implemented"
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 自动发现机制：从 OperationRegistry 动态感知新算子
# ─────────────────────────────────────────────────────────────────────────────

def _detect_status(cls) -> str:
    """
    通过 inspect 检测操作类的实现状态。

    检查规则：
      - execute() 源码中含有 'raise NotImplementedError' → "stub"
      - 否则 → "implemented"
    """
    import inspect
    try:
        source = inspect.getsource(cls.execute)
        if "raise NotImplementedError" in source:
            return "stub"
        return "implemented"
    except (OSError, TypeError):
        return "unknown"


def _infer_category(cls) -> str:
    """从 operation_type 属性推断 category 字符串"""
    op_type = getattr(cls, "operation_type", None)
    if op_type is None:
        return "unknown"
    raw = op_type.value if hasattr(op_type, "value") else str(op_type)
    return raw.lower()


def get_schema(name: str) -> Optional[Dict[str, Any]]:
    """
    获取指定操作的完整 schema。

    查找优先级：
      1. OPERATION_SCHEMAS 手工条目（最高优先级，支持覆盖 status/params/description）
      2. 算子类上定义的 PARAMS_SCHEMA 类变量
      3. 动态推断（仅 status、category、description 可自动获取，params 为空）

    Args:
        name: 操作注册名称

    Returns:
        schema 字典，或 None（操作未注册）
    """
    # ── 优先级 1：手工维护的静态条目 ─────────────────────────────────────────
    manual = OPERATION_SCHEMAS.get(name)

    # ── 从 OperationRegistry 获取操作类 ──────────────────────────────────────
    try:
        from multimodal_data_processor.core.pipeline import OperationRegistry
        cls = OperationRegistry.get_operation_class(name)
    except Exception:
        cls = None

    if cls is None:
        # 未注册的操作，只能返回手工条目（若有）
        return manual

    # ── 优先级 2：算子类上的 PARAMS_SCHEMA 类变量 ────────────────────────────
    class_schema: Optional[Dict[str, Any]] = getattr(cls, "PARAMS_SCHEMA", None)

    # ── 优先级 3：纯动态推断（兜底）─────────────────────────────────────────
    inferred: Dict[str, Any] = {
        "category":    _infer_category(cls),
        "description": (cls.__doc__ or "").strip().split("\n")[0],
        "status":      _detect_status(cls),
        "params":      {},
        "example":     {},
    }

    # ── 合并：手工 > class_schema > inferred ─────────────────────────────────
    merged = {**inferred}

    if class_schema:
        merged.update(class_schema)

    if manual:
        # 手工条目中只覆盖非空字段，保留动态推断的兜底
        for k, v in manual.items():
            if v not in (None, {}, []):
                merged[k] = v

    return merged


def refresh_from_registry() -> Dict[str, Dict[str, Any]]:
    """
    扫描 OperationRegistry 中的所有已注册操作，返回完整的动态 schema 字典。

    对每个操作调用 get_schema()，因此优先级规则同上。

    用途：
      - 在脚本中重新生成 function_tools.json
      - 检查哪些操作的 status 发生了变化

    Returns:
        { operation_name: schema_dict, ... }

    示例：
        from skills.schema_extractor import refresh_from_registry
        schemas = refresh_from_registry()
        for name, s in schemas.items():
            if s["status"] == "implemented":
                print(name, s["params"].keys())
    """
    try:
        from multimodal_data_processor.core.pipeline import OperationRegistry
        all_names = list(OperationRegistry._operations.keys())
    except Exception:
        all_names = list(OPERATION_SCHEMAS.keys())

    return {name: get_schema(name) for name in all_names}

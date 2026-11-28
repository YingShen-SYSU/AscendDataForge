"""
Function Tools 定义

包含可直接传给 Anthropic / OpenAI API 的 tools 参数的完整 JSON schema。

使用方式（Anthropic API）：
    import anthropic
    from skills import FUNCTION_TOOLS

    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        tools=FUNCTION_TOOLS,           # <── 直接传入
        messages=[{"role": "user", "content": "帮我统计 data/sample.json 的 token 数"}]
    )

使用方式（OpenAI-compatible API）：
    from skills import get_tools_json
    import json

    tools_openai = get_tools_json(format="openai")
    # 传给 openai.chat.completions.create(tools=...)
"""

import json
from typing import Any, Dict, List, Literal, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Anthropic 格式的 Function Tools 定义
# ─────────────────────────────────────────────────────────────────────────────

FUNCTION_TOOLS: List[Dict[str, Any]] = [

    # ── 1. list_operations ───────────────────────────────────────────────────
    {
        "name": "list_operations",
        "description": (
            "列出数据处理框架中所有可用操作及其摘要信息。"
            "可按 category 过滤，返回每个操作的名称、分类、描述和实现状态（implemented/stub/special）。"
            "建议在构建 pipeline 之前首先调用此工具了解可用能力。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": (
                        "按操作分类过滤，可选值：loading / saving / cleaning / filtering / "
                        "augmentation / formatting / deduplication / generation / selection / "
                        "aggregation / grouping / mapping / common。"
                        "不提供则返回全部操作。"
                    ),
                    "enum": [
                        "loading", "saving", "cleaning", "filtering",
                        "augmentation", "formatting", "deduplication",
                        "generation", "selection", "aggregation",
                        "grouping", "mapping", "common",
                    ],
                },
            },
            "required": [],
        },
    },

    # ── 2. describe_operation ─────────────────────────────────────────────────
    {
        "name": "describe_operation",
        "description": (
            "获取某个操作的完整参数说明、默认值和使用示例。"
            "在添加操作到 pipeline 前，调用此工具了解需要提供哪些参数。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "操作的注册名称，例如 'token_count_mapping'、'multimodal_loading'、"
                        "'quality_based_filter'。可通过 list_operations 获取所有可用名称。"
                    ),
                },
            },
            "required": ["name"],
        },
    },

    # ── 3. validate_pipeline_config ───────────────────────────────────────────
    {
        "name": "validate_pipeline_config",
        "description": (
            "在执行 pipeline 之前验证配置的合法性。"
            "检查操作名称是否已注册、必填参数是否提供、操作顺序是否合理，并返回错误和警告列表。"
            "建议在调用 execute_pipeline 之前先调用此工具。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "description": (
                        "pipeline 配置字典，格式：\n"
                        "{\n"
                        "  \"pipeline\": {\n"
                        "    \"operations\": [\n"
                        "      {\"name\": \"multimodal_loading\", \"params\": {\"data_paths\": [\"./data/sample.json\"]}},\n"
                        "      {\"name\": \"token_count_mapping\", \"params\": {\"text_field\": \"text\"}}\n"
                        "    ]\n"
                        "  }\n"
                        "}"
                    ),
                    "properties": {
                        "pipeline": {
                            "type": "object",
                            "properties": {
                                "operations": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "params": {"type": "object"},
                                        },
                                        "required": ["name"],
                                    },
                                },
                            },
                            "required": ["operations"],
                        },
                    },
                    "required": ["pipeline"],
                },
            },
            "required": ["config"],
        },
    },

    # ── 4. execute_pipeline ───────────────────────────────────────────────────
    {
        "name": "execute_pipeline",
        "description": (
            "执行完整的数据处理 pipeline 并返回结构化摘要。"
            "返回 session_id 供后续 get_tracking_report 查询。"
            "建议先调用 validate_pipeline_config 验证配置后再执行。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "description": (
                        "pipeline 配置字典，格式同 validate_pipeline_config 的 config 参数。\n"
                        "示例：\n"
                        "{\n"
                        "  \"pipeline\": {\n"
                        "    \"operations\": [\n"
                        "      {\"name\": \"text_loading\", \"params\": {\"data_paths\": [\"./data/token_count_sample.json\"]}},\n"
                        "      {\"name\": \"token_count_mapping\", \"params\": {\"text_field\": \"content\", \"tokenizer\": \"whitespace\"}},\n"
                        "      {\"name\": \"text_saving\", \"params\": {\"output_path\": \"./data/output\", \"format\": \"json\"}}\n"
                        "    ]\n"
                        "  }\n"
                        "}"
                    ),
                    "properties": {
                        "pipeline": {
                            "type": "object",
                            "required": ["operations"],
                        },
                    },
                    "required": ["pipeline"],
                },
                "session_id": {
                    "type": "string",
                    "description": (
                        "可选，为本次执行指定会话 ID，便于后续查询追踪报告。"
                        "不提供时自动生成 UUID。"
                    ),
                },
            },
            "required": ["config"],
        },
    },

    # ── 5. resume_pipeline ────────────────────────────────────────────────────
    {
        "name": "resume_pipeline",
        "description": (
            "从检查点恢复中断的 pipeline 执行。"
            "适用于 pipeline 因错误中断后，需要跳过已完成步骤继续执行的场景。"
            "checkpoint_id 来自上次 execute_pipeline 返回的 session_id。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "checkpoint_id": {
                    "type": "string",
                    "description": (
                        "检查点 ID，即上次 execute_pipeline 或 resume_pipeline 返回的 session_id。"
                        "框架会尝试从对应的检查点文件恢复执行状态。"
                    ),
                },
            },
            "required": ["checkpoint_id"],
        },
    },

    # ── 6. get_tracking_report ────────────────────────────────────────────────
    {
        "name": "get_tracking_report",
        "description": (
            "获取某次 pipeline 执行的详细数据变化追踪报告。"
            "报告包含每个操作前后的行数变化、新增/删除的列、操作耗时等信息。"
            "session_id 来自 execute_pipeline 的返回值。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "execute_pipeline 或 resume_pipeline 返回的 session_id",
                },
            },
            "required": ["session_id"],
        },
    },

    # ── 7. get_data_stats ─────────────────────────────────────────────────────
    {
        "name": "get_data_stats",
        "description": (
            "快速获取数据文件的基本统计信息（记录数、字段名、类型、样本记录），"
            "无需执行完整 pipeline。支持 .json / .jsonl / .csv 格式。"
            "适用于在设计 pipeline 前先了解数据结构。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "data_path": {
                    "type": "string",
                    "description": (
                        "数据文件路径（相对路径或绝对路径），"
                        "例如 './data/sample.json' 或 './data/token_count_sample.json'"
                    ),
                },
                "sample_size": {
                    "type": "integer",
                    "description": "返回的样本记录数，默认 5，最大建议 20",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 100,
                },
            },
            "required": ["data_path"],
        },
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def get_tools_json(
    format: Literal["anthropic", "openai"] = "anthropic",
    indent: int = 2,
) -> str:
    """
    返回 function tools 的 JSON 字符串。

    Args:
        format:  "anthropic"（默认）或 "openai"
        indent:  JSON 缩进空格数

    Returns:
        JSON 字符串，可直接写入文件或传给 API
    """
    if format == "anthropic":
        return json.dumps(FUNCTION_TOOLS, ensure_ascii=False, indent=indent)

    # OpenAI 格式：外层包一层 {"type": "function", "function": {...}}
    openai_tools = []
    for tool in FUNCTION_TOOLS:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        })
    return json.dumps(openai_tools, ensure_ascii=False, indent=indent)


def get_tool_by_name(name: str) -> Optional[Dict[str, Any]]:
    """返回指定名称的单个 tool 定义，不存在时返回 None"""
    for tool in FUNCTION_TOOLS:
        if tool["name"] == name:
            return tool
    return None

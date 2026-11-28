"""
发现类 Skills

list_operations   : 列出所有可用操作（支持按 category 过滤）
describe_operation: 获取某个操作的完整参数说明与示例
"""

from typing import Any, Dict, List, Optional

from ..schema_extractor import (
    OPERATION_SCHEMAS,
    ALL_CATEGORIES,
    list_by_category,
    get_schema,          # 三级优先级：手工 > PARAMS_SCHEMA > 动态推断
    refresh_from_registry,
)


def list_operations(category: Optional[str] = None) -> Dict[str, Any]:
    """
    列出所有可用操作及其摘要信息。

    Args:
        category: 可选，按操作分类过滤。有效值：
                  loading / saving / cleaning / filtering /
                  augmentation / formatting / deduplication /
                  generation / selection / aggregation /
                  grouping / mapping / common

    Returns:
        {
            "total": int,           # 当前筛选结果数量
            "categories": list,     # 所有可用 category（当 category 为 None 时有意义）
            "filter_applied": str | null,
            "operations": [
                {
                    "name": str,
                    "category": str,
                    "description": str,
                    "status": "implemented" | "stub" | "special",
                }
            ],
            "implemented_count": int,  # status=implemented 的数量
            "note": str,
        }

    Raises:
        ValueError: category 不在有效列表中
    """
    if category is not None and category not in ALL_CATEGORIES:
        return {
            "error": f"Unknown category: '{category}'",
            "valid_categories": ALL_CATEGORIES,
        }

    ops = list_by_category(category)

    implemented = [o for o in ops if o["status"] == "implemented"]
    stubs = [o for o in ops if o["status"] == "stub"]
    special = [o for o in ops if o["status"] == "special"]

    return {
        "total": len(ops),
        "categories": ALL_CATEGORIES if category is None else [category],
        "filter_applied": category,
        "operations": ops,
        "implemented_count": len(implemented),
        "stub_count": len(stubs),
        "special_count": len(special),
        "note": (
            "status='implemented' 表示可直接使用；"
            "status='stub' 表示操作框架已注册但尚未实现（执行时会报错）；"
            "status='special' 表示需通过 Python API 特殊处理。"
            "建议优先使用 implemented 操作。"
        ),
    }


def describe_operation(name: str) -> Dict[str, Any]:
    """
    获取指定操作的完整参数说明与使用示例。

    Args:
        name: 操作注册名称，例如 'token_count_mapping'、'multimodal_loading'

    Returns:
        {
            "name": str,
            "category": str,
            "description": str,
            "status": str,
            "params": {
                "<param_name>": {
                    "type": str | list,
                    "required": bool,
                    "default": any,           # 仅当 required=False 时存在
                    "description": str,
                    "enum": list,             # 仅当有固定枚举值时存在
                }
            },
            "required_params": list[str],     # 必填参数名列表
            "optional_params": list[str],     # 选填参数名列表
            "example": dict,                  # 可直接使用的参数示例
            "usage_hint": str,                # 使用建议
        }

    若操作不存在，返回:
        { "error": str, "suggestion": str }
    """
    schema = get_schema(name)   # 三级优先级自动解析
    if schema is None:
        # 尝试给出最相近的建议（覆盖所有注册操作名）
        try:
            from multimodal_data_processor.core.pipeline import OperationRegistry
            all_names = list(OperationRegistry._operations.keys())
        except Exception:
            all_names = list(OPERATION_SCHEMAS.keys())
        similar = [n for n in all_names if name.lower() in n.lower() or n.lower() in name.lower()]
        return {
            "error": f"Operation '{name}' not found in registry.",
            "suggestion": (
                f"Did you mean one of: {similar[:5]}? "
                "Use list_operations() to see all available operations."
            ),
        }

    params = schema.get("params", {})
    required_params = [k for k, v in params.items() if v.get("required", False)]
    optional_params = [k for k, v in params.items() if not v.get("required", False)]

    # 构建 usage_hint
    if schema["status"] == "stub":
        hint = (
            f"⚠️  '{name}' 当前状态为 stub，调用 execute() 会抛出 NotImplementedError。"
            "该操作框架已注册，但核心逻辑尚待实现。"
        )
    elif schema["status"] == "special":
        hint = (
            f"'{name}' 需要通过 Python API 直接实例化，不能通过字符串配置驱动。"
            "请参考 examples/ 目录中的示例代码。"
        )
    elif required_params:
        hint = (
            f"使用此操作时，必须提供参数: {required_params}。"
            f"在 pipeline config 的 params 字典中传入。"
        )
    else:
        hint = f"'{name}' 所有参数均有默认值，可以无参数直接使用。"

    return {
        "name": name,
        "category": schema["category"],
        "description": schema["description"],
        "status": schema["status"],
        "params": params,
        "required_params": required_params,
        "optional_params": optional_params,
        "example": schema.get("example", {}),
        "usage_hint": hint,
    }

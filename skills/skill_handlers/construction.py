"""
构建类 Skills

validate_pipeline_config: 在执行前验证 pipeline 配置的合法性
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..schema_extractor import OPERATION_SCHEMAS


@dataclass
class ValidationResult:
    """验证结果，聚合 errors / warnings 并提供汇总文本。"""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    operations_checked: int = 0

    @property
    def valid(self) -> bool:
        return len(self.errors) == 0

    @property
    def summary(self) -> str:
        n_ops = self.operations_checked
        if self.valid and not self.warnings:
            return f"✅ 配置合法，共 {n_ops} 个操作，可以执行"
        if self.valid:
            return f"⚠️  配置合法，但有 {len(self.warnings)} 个警告，请确认后执行"
        return f"❌ 配置无效，{len(self.errors)} 个错误需修复后才能执行"

    def merge(self, other: "ValidationResult") -> None:
        """将另一个结果合并到自身。"""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        if other.operations_checked:
            self.operations_checked = other.operations_checked

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "operations_checked": self.operations_checked,
            "summary": self.summary,
        }


# ── 分层验证函数 ───────────────────────────────────────────────────────────────

def _validate_structure(config: Any) -> tuple[ValidationResult, Any]:
    """验证顶层结构，返回 (result, operations列表或None)。"""
    result = ValidationResult()

    if not isinstance(config, dict):
        result.errors.append("config 必须是一个字典（dict）")
        return result, None

    pipeline_section = config.get("pipeline")
    if pipeline_section is None:
        result.errors.append("缺少顶层 'pipeline' 键，请使用 {'pipeline': {'operations': [...]}} 格式")
        return result, None

    if not isinstance(pipeline_section, dict):
        result.errors.append("'pipeline' 必须是一个字典")
        return result, None

    operations = pipeline_section.get("operations")
    if operations is None:
        result.errors.append("缺少 pipeline.operations 列表")
        return result, None

    if not isinstance(operations, list):
        result.errors.append("pipeline.operations 必须是一个列表")
        return result, None

    if not operations:
        result.warnings.append("pipeline.operations 为空，执行后将直接返回输入数据集（或 None）")

    return result, operations


def _validate_operations(operations: List[Any]) -> ValidationResult:
    """逐操作检查：名称注册、必填参数、stub/special 状态。"""
    result = ValidationResult(operations_checked=len(operations))

    for idx, op_config in enumerate(operations):
        pos = f"第 {idx + 1} 个操作"

        if not isinstance(op_config, dict):
            result.errors.append(f"{pos}：操作配置必须是字典，得到 {type(op_config).__name__}")
            continue

        op_name = op_config.get("name")
        if not op_name:
            result.errors.append(f"{pos}：缺少 'name' 字段")
            continue
        if not isinstance(op_name, str):
            result.errors.append(f"{pos}：'name' 必须是字符串，得到 {type(op_name).__name__}")
            continue

        schema = OPERATION_SCHEMAS.get(op_name)
        if schema is None:
            similar = [n for n in OPERATION_SCHEMAS if op_name.lower() in n.lower() or n.lower() in op_name.lower()]
            hint = f"（相似操作：{similar[:3]}）" if similar else "（请用 list_operations() 查看所有可用操作）"
            result.errors.append(f"{pos} '{op_name}'：操作未注册 {hint}")
            continue

        if schema["status"] == "stub":
            result.warnings.append(
                f"{pos} '{op_name}'：status=stub，执行时会抛出 NotImplementedError。"
                "该操作尚未实现，请用已实现的替代操作（status=implemented）。"
            )
        if schema["status"] == "special":
            result.warnings.append(
                f"{pos} '{op_name}'：status=special，"
                "此操作需通过 Python API 传入 Operation 实例，不支持字符串配置驱动。"
            )

        provided_params = op_config.get("params") or {}
        if not isinstance(provided_params, dict):
            result.errors.append(f"{pos} '{op_name}'：params 必须是字典")
            provided_params = {}

        for param, spec in schema.get("params", {}).items():
            if spec.get("required", False) and param not in provided_params:
                result.errors.append(
                    f"{pos} '{op_name}'：缺少必填参数 '{param}'。请在 params 中提供此字段。"
                )

    return result


def _validate_order(operations: List[Any]) -> ValidationResult:
    """检查操作顺序合理性（loading 位置、saving 收尾、全 loading）。"""
    result = ValidationResult()

    categories = [
        (OPERATION_SCHEMAS[op["name"]]["category"] if isinstance(op, dict) and OPERATION_SCHEMAS.get(op.get("name")) else "unknown")
        for op in operations
    ]

    def op_name(idx: int) -> str:
        op = operations[idx]
        return op.get("name", "") if isinstance(op, dict) else ""

    # 规则0：首个操作非 loading
    if categories and categories[0] not in ("loading", "unknown"):
        result.warnings.append(
            f"第 1 个操作 '{op_name(0)}' 的 category 为 '{categories[0]}'，"
            "不是 loading 类。若没有外部传入数据集，pipeline 会从 None 开始执行，可能出错。"
        )

    # 规则1：loading 出现在非 loading 之后 → ERROR
    seen_non_loading = False
    for idx, cat in enumerate(categories):
        if cat not in ("loading", "unknown"):
            seen_non_loading = True
        elif cat == "loading" and seen_non_loading:
            result.errors.append(
                f"第 {idx + 1} 个操作 '{op_name(idx)}' 是 loading 类，"
                "但其前面已存在非 loading 操作。"
                "LoadingOperation 在数据集已存在时是 no-op，请检查操作顺序。"
            )

    # 规则2：末尾非 saving → WARNING
    if categories and categories[-1] not in ("saving", "unknown"):
        result.warnings.append(
            f"最后一个操作 '{op_name(len(categories) - 1)}' 的 category 为 '{categories[-1]}'，"
            "不是 saving 类。处理结果不会持久化，如需保存请在末尾添加 saving 操作。"
        )

    # 规则3：全部 loading → WARNING
    if categories and all(c in ("loading", "unknown") for c in categories):
        result.warnings.append("所有操作均为 loading 类，没有任何数据处理步骤，请确认是否遗漏操作。")

    return result


# ── 公共入口 ───────────────────────────────────────────────────────────────────

def validate_pipeline_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    在执行前验证 pipeline 配置的合法性。

    检查内容：
      1. 顶层结构（必须包含 pipeline.operations）
      2. 每个操作的 name 是否已注册
      3. 每个操作的必填参数是否提供
      4. 每个操作的 status（warn 用户 stub 操作将在运行时报错）
      5. 操作顺序合理性：
         - 首个操作应为 loading 类，否则 warn
         - loading 出现在非 loading 之后 → error
         - 末尾不是 saving → warning
         - 全部操作均为 loading → warning

    Returns:
        {"valid": bool, "errors": list, "warnings": list,
         "operations_checked": int, "summary": str}
    """
    struct_result, operations = _validate_structure(config)

    # 顶层结构有错或操作列表为空，直接返回
    if struct_result.errors or not operations:
        return struct_result.to_dict()

    result = ValidationResult()
    result.merge(struct_result)
    result.merge(_validate_operations(operations))
    result.merge(_validate_order(operations))
    return result.to_dict()

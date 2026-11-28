"""
分析类 Skills

get_tracking_report : 获取某次 pipeline 执行的数据变化追踪报告
get_data_stats      : 获取数据文件的基本统计信息（无需执行 pipeline）
"""

import json
import os
from typing import Any, Dict, List, Optional


def get_tracking_report(session_id: str) -> Dict[str, Any]:
    """
    获取某次 pipeline 执行的详细数据变化追踪报告。

    必须先调用 execute_pipeline() 并使用其返回的 session_id。

    Args:
        session_id: execute_pipeline() 或 resume_pipeline() 返回的 session_id

    Returns:
        {
            "session_id": str,
            "pipeline_id": str,
            "status": str,
            "total_operations": int,
            "total_input_records": int | null,
            "total_output_records": int | null,
            "operations": [
                {
                    "index": int,
                    "operation_id": str,
                    "name": str,
                    "type": str,
                    "start_time": str,
                    "end_time": str | null,
                    "duration_ms": float | null,
                    "input_rows": int | null,
                    "output_rows": int | null,
                    "input_columns": list[str],
                    "output_columns": list[str],
                    "columns_added": list[str],
                    "columns_removed": list[str],
                    "rows_delta": int | null,
                    "parameters": dict,
                    "success": bool,
                    "error_message": str | null,
                }
            ],
            "error": str | null,
        }
    """
    # 延迟导入避免循环依赖
    from .execution import _SESSIONS

    if session_id not in _SESSIONS:
        return {
            "session_id": session_id,
            "error": (
                f"会话 '{session_id}' 不存在。"
                "请确认 session_id 来自 execute_pipeline() 的返回值，"
                "且在同一进程内（重启进程后会话丢失）。"
            ),
            "pipeline_id": None,
            "status": None,
            "total_operations": 0,
            "total_input_records": None,
            "total_output_records": None,
            "operations": [],
        }

    session = _SESSIONS[session_id]
    tracking_report = session.get("tracking_report")

    if tracking_report is None:
        return {
            "session_id": session_id,
            "error": "该会话没有追踪数据（可能执行时未启用 tracking 或发生了初始化错误）",
            "pipeline_id": None,
            "status": session.get("status"),
            "total_operations": 0,
            "total_input_records": None,
            "total_output_records": None,
            "operations": [],
        }

    # tracking_report 本身即 TrackingMetadata 对象，直接访问属性
    operations_detail = []
    for i, op_info in enumerate(tracking_report.operations):
        # 提取列信息
        input_cols = (
            op_info.input_stats.get("sample_keys", [])
            if op_info.input_stats else []
        )
        output_cols = (
            op_info.output_stats.get("sample_keys", [])
            if op_info.output_stats else []
        )
        columns_added = list(set(output_cols) - set(input_cols))
        columns_removed = list(set(input_cols) - set(output_cols))

        input_rows = op_info.input_stats.get("num_rows") if op_info.input_stats else None
        output_rows = op_info.output_stats.get("num_rows") if op_info.output_stats else None
        rows_delta = (output_rows - input_rows) if (input_rows is not None and output_rows is not None) else None

        # 计算耗时
        duration_ms = None
        if op_info.start_time and op_info.end_time:
            duration_ms = round(
                (op_info.end_time - op_info.start_time).total_seconds() * 1000, 2
            )

        operations_detail.append({
            "index": i + 1,
            "operation_id": op_info.operation_id,
            "name": op_info.operation_name,
            "type": (
                op_info.operation_type.value
                if hasattr(op_info.operation_type, "value")
                else str(op_info.operation_type)
            ),
            "start_time": op_info.start_time.isoformat() if op_info.start_time else None,
            "end_time": op_info.end_time.isoformat() if op_info.end_time else None,
            "duration_ms": duration_ms,
            "input_rows": input_rows,
            "output_rows": output_rows,
            "input_columns": input_cols,
            "output_columns": output_cols,
            "columns_added": columns_added,
            "columns_removed": columns_removed,
            "rows_delta": rows_delta,
            "parameters": op_info.parameters or {},
            "success": op_info.success,
            "error_message": op_info.error_message,
        })

    return {
        "session_id": session_id,
        "pipeline_id": tracking_report.pipeline_id,
        "status": session.get("status"),
        "total_operations": len(tracking_report.operations),
        "total_input_records": tracking_report.total_input_records or None,
        "total_output_records": tracking_report.total_output_records or None,
        "operations": operations_detail,
        "error": None,
    }


def get_data_stats(
    data_path: str,
    sample_size: int = 5,
) -> Dict[str, Any]:
    """
    获取数据文件的基本统计信息，无需执行完整 pipeline。

    支持 .json / .jsonl 格式。

    Args:
        data_path:   数据文件路径（相对或绝对）
        sample_size: 返回的样本记录数（默认 5）

    Returns:
        {
            "path": str,
            "exists": bool,
            "format": str | null,
            "record_count": int | null,
            "fields": list[str],
            "sample": list[dict],     # 前 N 条记录
            "error": str | null,
        }
    """
    abs_path = os.path.abspath(data_path)

    if not os.path.exists(abs_path):
        return {
            "path": abs_path,
            "exists": False,
            "format": None,
            "record_count": None,
            "fields": [],
            "field_types": {},
            "sample": [],
            "error": f"文件不存在: {abs_path}",
        }

    ext = os.path.splitext(abs_path)[1].lower()
    records: List[Dict] = []

    try:
        if ext == ".json":
            with open(abs_path, "r", encoding="utf-8") as f:
                raw = f.read()
            try:
                data = json.loads(raw)
                if isinstance(data, list):
                    records = data
                elif isinstance(data, dict):
                    records = [data]
            except json.JSONDecodeError:
                # 可能是 JSONL 格式（每行一个 JSON）但扩展名写成了 .json
                for line in raw.splitlines():
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

        elif ext in (".jsonl", ".ndjson"):
            with open(abs_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

        elif ext == ".csv":
            import csv
            with open(abs_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                records = list(reader)

        else:
            return {
                "path": abs_path,
                "exists": True,
                "format": ext,
                "record_count": None,
                "fields": [],
                "field_types": {},
                "sample": [],
                "error": (
                    f"不支持直接统计 '{ext}' 格式。"
                    "请先通过 execute_pipeline 加载数据，再用 get_tracking_report 查看统计。"
                ),
            }

    except Exception as e:
        return {
            "path": abs_path,
            "exists": True,
            "format": ext,
            "record_count": None,
            "fields": [],
            "field_types": {},
            "sample": [],
            "error": f"读取文件失败: {str(e)}",
        }

    # 提取字段名
    fields: List[str] = []
    if records:
        first = records[0]
        if isinstance(first, dict):
            fields = list(first.keys())

    # 字段值类型分析
    field_types: Dict[str, str] = {}
    if records and fields:  # noqa: SIM102
        for field in fields:
            sample_values = [r.get(field) for r in records[:20] if isinstance(r, dict)]
            non_null = [v for v in sample_values if v is not None]
            if non_null:
                t = type(non_null[0]).__name__
                field_types[field] = t
            else:
                field_types[field] = "null"

    sample = records[:sample_size]

    return {
        "path": abs_path,
        "exists": True,
        "format": ext,
        "record_count": len(records),
        "fields": fields,
        "field_types": field_types,
        "sample": sample,
        "error": None,
    }

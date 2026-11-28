"""
执行类 Skills

execute_pipeline : 执行完整 pipeline 并返回结构化摘要
resume_pipeline  : 从检查点恢复 pipeline 执行

内部使用 _SESSIONS 字典在进程内保存会话状态，
供后续 get_tracking_report() 查询使用。
"""

import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

# 进程内会话存储：session_id -> SessionState
_SESSIONS: Dict[str, Dict[str, Any]] = {}


def _extract_row_count(dataset) -> Optional[int]:
    """安全地从 MultimodalDataset 或 Ray Dataset 中获取行数"""
    if dataset is None:
        return None
    try:
        # MultimodalDataset 包装器
        if hasattr(dataset, "dataset"):
            return dataset.dataset.count()
        # 裸 Ray Dataset
        return dataset.count()
    except Exception:
        return None


def _extract_schema_names(dataset) -> List[str]:
    """安全地提取数据集列名"""
    try:
        raw = dataset.dataset if hasattr(dataset, "dataset") else dataset
        schema = raw.schema()
        if hasattr(schema, "names"):
            return list(schema.names)
    except Exception:
        pass
    return []


def _build_operations_summary(tracking_report) -> List[Dict[str, Any]]:
    """从追踪报告中提取每个操作的简要变化信息"""
    summary = []
    if tracking_report is None:
        return summary

    try:
        # tracking_report 本身即 TrackingMetadata 对象，直接访问 .operations
        for i, op_info in enumerate(tracking_report.operations):
            rows_in = op_info.input_stats.get("num_rows") if op_info.input_stats else None
            rows_out = op_info.output_stats.get("num_rows") if op_info.output_stats else None

            columns_added = []
            columns_removed = []
            rows_removed = 0
            rows_added = 0

            for change in op_info.changes:
                change_type = change.change_type.value if hasattr(change.change_type, "value") else str(change.change_type)
                if change_type == "column_added":
                    columns_added = change.columns_affected or []
                elif change_type == "column_removed":
                    columns_removed = change.columns_affected or []
                elif change_type == "row_removed":
                    rows_removed = change.count
                elif change_type == "row_added":
                    rows_added = change.count

            summary.append({
                "index": i + 1,
                "name": op_info.operation_name,
                "type": op_info.operation_type.value if hasattr(op_info.operation_type, "value") else str(op_info.operation_type),
                "rows_in": rows_in,
                "rows_out": rows_out,
                "rows_removed": rows_removed,
                "rows_added": rows_added,
                "columns_added": columns_added,
                "columns_removed": columns_removed,
                "success": op_info.success,
                "error_message": op_info.error_message,
            })
    except Exception as e:
        summary.append({"error": f"追踪报告解析失败: {str(e)}"})

    return summary


def execute_pipeline(
    config: Dict[str, Any],
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    执行完整 pipeline 并返回结构化摘要。

    Args:
        config:     pipeline 配置字典，格式：
                    {
                        "pipeline": {
                            "operations": [
                                {"name": "multimodal_loading", "params": {...}},
                                {"name": "token_count_mapping", "params": {...}},
                                ...
                            ]
                        }
                    }
        session_id: 可选，为本次执行指定会话 ID（用于后续 get_tracking_report 查询）；
                    为空时自动生成。

    Returns:
        {
            "session_id": str,          # 本次执行的会话 ID
            "status": "success" | "error",
            "error_message": str | null,
            "start_time": str,          # ISO 8601 格式
            "end_time": str,
            "duration_seconds": float,
            "operations_total": int,
            "operations_executed": int,
            "input_records": int | null, # 首个操作的输入行数（若有外部输入）
            "output_records": int | null, # 最终输出行数
            "output_columns": list[str],  # 最终输出列名
            "operations_summary": [     # 每个操作的变化摘要
                {
                    "index": int,
                    "name": str,
                    "type": str,
                    "rows_in": int | null,
                    "rows_out": int | null,
                    "rows_removed": int,
                    "rows_added": int,
                    "columns_added": list[str],
                    "columns_removed": list[str],
                    "success": bool,
                    "error_message": str | null,
                }
            ],
            "note": str,
        }
    """
    # 延迟导入，避免在 import skills 时触发 Ray 初始化
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

    from multimodal_data_processor.core.pipeline import MultimodalPipeline

    sid = session_id or str(uuid.uuid4())
    start_dt = datetime.now()
    start_ts = time.time()

    # ── 解析配置 ─────────────────────────────────────────────────────────────
    pipeline_section = config.get("pipeline", {})
    operations_config: List[Dict[str, Any]] = pipeline_section.get("operations", [])

    if not operations_config:
        return {
            "session_id": sid,
            "status": "error",
            "error_message": "config.pipeline.operations 为空，无操作可执行",
            "start_time": start_dt.isoformat(),
            "end_time": datetime.now().isoformat(),
            "duration_seconds": 0.0,
            "operations_total": 0,
            "operations_executed": 0,
            "input_records": None,
            "output_records": None,
            "output_columns": [],
            "operations_summary": [],
            "note": "请先用 validate_pipeline_config() 验证配置",
        }

    # ── 创建 Pipeline ─────────────────────────────────────────────────────────
    try:
        pipeline = MultimodalPipeline(enable_tracking=True)
    except Exception as e:
        return {
            "session_id": sid,
            "status": "error",
            "error_message": f"Pipeline 初始化失败: {str(e)}",
            "start_time": start_dt.isoformat(),
            "end_time": datetime.now().isoformat(),
            "duration_seconds": round(time.time() - start_ts, 3),
            "operations_total": len(operations_config),
            "operations_executed": 0,
            "input_records": None,
            "output_records": None,
            "output_columns": [],
            "operations_summary": [],
            "note": "",
        }

    # ── 添加操作 ─────────────────────────────────────────────────────────────
    for op_config in operations_config:
        op_name = op_config.get("name", "")
        op_params = op_config.get("params") or {}
        try:
            pipeline.add_operation(op_name, op_params)
        except Exception as e:
            return {
                "session_id": sid,
                "status": "error",
                "error_message": f"添加操作 '{op_name}' 失败: {str(e)}",
                "start_time": start_dt.isoformat(),
                "end_time": datetime.now().isoformat(),
                "duration_seconds": round(time.time() - start_ts, 3),
                "operations_total": len(operations_config),
                "operations_executed": 0,
                "input_records": None,
                "output_records": None,
                "output_columns": [],
                "operations_summary": [],
                "note": "请用 list_operations() 确认操作名称是否正确",
            }

    # ── 执行 Pipeline ─────────────────────────────────────────────────────────
    result_dataset = None
    exec_error = None
    ops_executed = 0

    try:
        result_dataset = pipeline.run()
        ops_executed = len(operations_config)
    except Exception as e:
        exec_error = str(e)
        # 估算执行到第几个操作
        tracking = pipeline.get_tracking_report()
        if tracking and hasattr(tracking, "tracking_metadata"):
            ops_executed = len(tracking.tracking_metadata.operations)

    end_dt = datetime.now()
    duration = round(time.time() - start_ts, 3)

    # ── 收集追踪信息 ──────────────────────────────────────────────────────────
    tracking_report = None
    try:
        tracking_report = pipeline.get_tracking_report()
    except Exception:
        pass

    ops_summary = _build_operations_summary(tracking_report)
    output_records = _extract_row_count(result_dataset)
    output_columns = _extract_schema_names(result_dataset) if result_dataset else []

    # ── 保存会话状态 ──────────────────────────────────────────────────────────
    _SESSIONS[sid] = {
        "pipeline": pipeline,
        "result_dataset": result_dataset,
        "config": config,
        "start_time": start_dt,
        "end_time": end_dt,
        "tracking_report": tracking_report,
        "status": "error" if exec_error else "success",
        "error_message": exec_error,
    }

    status = "error" if exec_error else "success"
    note = (
        f"会话 ID '{sid}' 已保存，可通过 get_tracking_report(session_id='{sid}') 查看详细追踪报告。"
        "注：每步的 rows_in/rows_out/columns_added 由内部 DataTracker 提供，"
        "若显示 null/[] 属已知兼容性限制，整体 output_records 和 output_columns 数据仍准确。"
        if not exec_error else
        f"执行失败。错误信息：{exec_error}"
    )

    return {
        "session_id": sid,
        "status": status,
        "error_message": exec_error,
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat(),
        "duration_seconds": duration,
        "operations_total": len(operations_config),
        "operations_executed": ops_executed,
        "input_records": None,
        "output_records": output_records,
        "output_columns": output_columns,
        "operations_summary": ops_summary,
        "note": note,
    }


def resume_pipeline(checkpoint_id: str) -> Dict[str, Any]:
    """
    从已有检查点恢复 pipeline 执行。

    注意：需要同一进程内已有包含该 checkpoint_id 的 session，
    或者 checkpoint 文件存在于 ./checkpoints/ 目录下。

    Args:
        checkpoint_id: 检查点 ID（由上次 execute_pipeline 返回的 session_id，
                       或 pipeline.save_checkpoint_now() 生成的 checkpoint 名称）

    Returns:
        同 execute_pipeline 的返回结构，附加：
        {
            "resumed_from": str,   # checkpoint_id
            ...
        }
    """
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

    from multimodal_data_processor.core.pipeline import MultimodalPipeline
    from multimodal_data_processor.checkpoint.checkpoint_manager import CheckpointConfig

    # 先查进程内 session
    if checkpoint_id in _SESSIONS:
        session = _SESSIONS[checkpoint_id]
        prev_config = session.get("config", {})
    else:
        prev_config = {}

    start_dt = datetime.now()
    start_ts = time.time()

    checkpoint_config = CheckpointConfig(
        enabled=True,
        checkpoint_dir="./checkpoints",
    )

    try:
        pipeline = MultimodalPipeline(
            config=prev_config if prev_config else None,
            enable_tracking=True,
            checkpoint_config=checkpoint_config,
        )

        # 若 prev_config 中有操作，重新添加（resume 时从断点继续）
        pipeline_section = prev_config.get("pipeline", {})
        for op_cfg in pipeline_section.get("operations", []):
            pipeline.add_operation(op_cfg.get("name", ""), op_cfg.get("params") or {})

        result_dataset = pipeline.run(resume_from_checkpoint=True)
    except Exception as e:
        return {
            "session_id": checkpoint_id,
            "resumed_from": checkpoint_id,
            "status": "error",
            "error_message": f"恢复执行失败: {str(e)}",
            "start_time": start_dt.isoformat(),
            "end_time": datetime.now().isoformat(),
            "duration_seconds": round(time.time() - start_ts, 3),
            "operations_total": 0,
            "operations_executed": 0,
            "input_records": None,
            "output_records": None,
            "output_columns": [],
            "operations_summary": [],
            "note": "请确认 checkpoint 文件存在于 ./checkpoints/ 目录",
            "resumed_from": checkpoint_id,
        }

    end_dt = datetime.now()
    duration = round(time.time() - start_ts, 3)

    tracking_report = None
    try:
        tracking_report = pipeline.get_tracking_report()
    except Exception:
        pass

    ops_summary = _build_operations_summary(tracking_report)
    output_records = _extract_row_count(result_dataset)
    output_columns = _extract_schema_names(result_dataset) if result_dataset else []

    new_sid = str(uuid.uuid4())
    _SESSIONS[new_sid] = {
        "pipeline": pipeline,
        "result_dataset": result_dataset,
        "config": prev_config,
        "start_time": start_dt,
        "end_time": end_dt,
        "tracking_report": tracking_report,
        "status": "success",
        "error_message": None,
    }

    return {
        "session_id": new_sid,
        "resumed_from": checkpoint_id,
        "status": "success",
        "error_message": None,
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat(),
        "duration_seconds": duration,
        "operations_total": len(pipeline.operations),
        "operations_executed": len(pipeline.operations),
        "input_records": None,
        "output_records": output_records,
        "output_columns": output_columns,
        "operations_summary": ops_summary,
        "note": f"从 checkpoint '{checkpoint_id}' 恢复成功，新会话 ID 为 '{new_sid}'",
    }

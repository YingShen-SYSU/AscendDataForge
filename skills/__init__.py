"""
Skills Layer - LLM Agent 友好的数据处理框架接口

提供 7 个结构化工具，支持 Anthropic / OpenAI function calling 格式：
  - list_operations       : 列出所有可用操作及其分类
  - describe_operation    : 获取某个操作的详细参数说明
  - validate_pipeline_config : 在执行前验证 pipeline 配置合法性
  - execute_pipeline      : 执行完整 pipeline 并返回结构化摘要
  - resume_pipeline       : 从检查点恢复 pipeline 执行
  - get_tracking_report   : 获取某次执行的数据变化追踪报告
  - get_data_stats        : 获取数据文件的基本统计信息

人类程序员继续通过 multimodal_data_processor 包使用原始 Python API，本层不影响任何现有代码。

快速开始（在 Agent 代码中使用）:
    from skills import execute_pipeline, FUNCTION_TOOLS

    # 将 FUNCTION_TOOLS 传给 LLM API 的 tools 参数
    # 然后通过 execute_pipeline(config) 执行处理流程
"""

from .skill_handlers.discovery import list_operations, describe_operation
from .skill_handlers.construction import validate_pipeline_config
from .skill_handlers.execution import execute_pipeline, resume_pipeline
from .skill_handlers.analysis import get_tracking_report, get_data_stats
from .function_tools import FUNCTION_TOOLS, get_tools_json, get_tool_by_name

__all__ = [
    # 工具函数
    "list_operations",
    "describe_operation",
    "validate_pipeline_config",
    "execute_pipeline",
    "resume_pipeline",
    "get_tracking_report",
    "get_data_stats",
    # function calling 定义
    "FUNCTION_TOOLS",
    "get_tools_json",
    "get_tool_by_name",
]

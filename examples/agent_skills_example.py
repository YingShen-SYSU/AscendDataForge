#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Agent Skills 使用示例

展示如何将 skills/ 层暴露的 7 个工具集成到 LLM Agent 中，
包含两种使用方式：

  方式 A：模拟 Agent 工具调用循环（无需 API Key，可直接运行）
  方式 B：接入 Anthropic API 的真实 Agent 循环（需要 ANTHROPIC_API_KEY）

运行方式:
    cd /mnt/c/WorkSpace/data_preprocess

    # 方式 A（无需 API Key）
    python examples/agent_skills_example.py

    # 方式 B（需要 API Key）
    ANTHROPIC_API_KEY=sk-ant-... python examples/agent_skills_example.py --api
"""

import json
import os
import sys

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Windows 编码补丁（必须在 Ray 相关导入之前）
from multimodal_data_processor.utils.windows_compat import patch_windows_unicode_logging
patch_windows_unicode_logging()

# ─── 导入 Skills 层（所有工具函数 + Function Tools JSON 定义）───────────────
from skills import (
    list_operations,
    describe_operation,
    validate_pipeline_config,
    execute_pipeline,
    get_tracking_report,
    get_data_stats,
    FUNCTION_TOOLS,
    get_tools_json,
)

DATA_FILE = os.path.join(PROJECT_ROOT, "data", "token_count_sample.json")


# =============================================================================
# 工具分发器：根据 LLM 返回的 tool_name + tool_input 调用对应函数
# =============================================================================

def dispatch_tool(tool_name: str, tool_input: dict) -> str:
    """
    将 LLM 返回的工具调用分发给对应的 skill handler。

    返回 JSON 字符串，作为 tool_result 回传给 LLM。
    """
    handlers = {
        "list_operations":          lambda i: list_operations(**i),
        "describe_operation":       lambda i: describe_operation(**i),
        "validate_pipeline_config": lambda i: validate_pipeline_config(**i),
        "execute_pipeline":         lambda i: execute_pipeline(**i),
        "resume_pipeline":          lambda i: __import__("skills").resume_pipeline(**i),
        "get_tracking_report":      lambda i: get_tracking_report(**i),
        "get_data_stats":           lambda i: get_data_stats(**i),
    }

    if tool_name not in handlers:
        result = {"error": f"Unknown tool: '{tool_name}'"}
    else:
        try:
            result = handlers[tool_name](tool_input)
        except Exception as exc:
            result = {"error": str(exc)}

    return json.dumps(result, ensure_ascii=False, indent=2, default=str)


# =============================================================================
# 方式 A：模拟 Agent 工具调用循环（无 API，用于快速验证）
# =============================================================================

def run_simulated_agent():
    """
    模拟 Agent 完成一个完整任务的工具调用序列：
      1. 了解数据 → get_data_stats
      2. 发现可用操作 → list_operations
      3. 了解参数细节 → describe_operation
      4. 验证配置 → validate_pipeline_config
      5. 执行 pipeline → execute_pipeline
      6. 查看结果 → get_tracking_report
    """
    print("=" * 65)
    print("  方式 A：模拟 Agent 工具调用循环")
    print("=" * 65)
    print("任务：统计 data/token_count_sample.json 中每条记录的 token 数")
    print()

    # ── Step 1: 了解数据文件 ──────────────────────────────────────────────────
    _agent_call(
        step=1,
        thought="先了解数据文件的结构，再决定用什么操作处理它",
        tool="get_data_stats",
        inputs={"data_path": DATA_FILE, "sample_size": 2},
    )

    # ── Step 2: 列出 mapping 类操作 ───────────────────────────────────────────
    _agent_call(
        step=2,
        thought="数据有 content 字段，我需要统计 token 数。先看看 mapping 类有哪些可用操作",
        tool="list_operations",
        inputs={"category": "mapping"},
    )

    # ── Step 3: 查看 token_count_mapping 的详细参数 ───────────────────────────
    _agent_call(
        step=3,
        thought="发现了 token_count_mapping，了解它需要哪些参数",
        tool="describe_operation",
        inputs={"name": "token_count_mapping"},
    )

    # ── Step 4: 构造并验证 pipeline 配置 ─────────────────────────────────────
    config = {
        "pipeline": {
            "operations": [
                {
                    "name": "text_loading",
                    "params": {"data_paths": [DATA_FILE]},
                },
                {
                    "name": "token_count_mapping",
                    "params": {
                        "text_field": "content",
                        "token_count_field": "token_count",
                        "char_count_field": "char_count",
                        "tokenizer": "char",   # 按字符计数（适合中文）
                        "print_stats": False,
                    },
                },
            ]
        }
    }

    _agent_call(
        step=4,
        thought="配置已组装好，先验证合法性再执行",
        tool="validate_pipeline_config",
        inputs={"config": config},
    )

    # ── Step 5: 执行 pipeline ──────────────────────────────────────────────────
    raw_result = _agent_call(
        step=5,
        thought="配置合法，开始执行",
        tool="execute_pipeline",
        inputs={"config": config},
    )
    session_id = json.loads(raw_result).get("session_id")

    # ── Step 6: 查看追踪报告 ───────────────────────────────────────────────────
    if session_id:
        _agent_call(
            step=6,
            thought=f"pipeline 执行完成（session_id={session_id[:8]}...），查看详细追踪报告",
            tool="get_tracking_report",
            inputs={"session_id": session_id},
        )

    print("\n✅  模拟 Agent 任务完成！\n")


def _agent_call(step: int, thought: str, tool: str, inputs: dict) -> str:
    """打印 Agent 的思考过程和工具调用结果"""
    print(f"── Step {step}: {tool} " + "─" * max(0, 55 - len(tool)))
    print(f"  💭 Agent 思考：{thought}")
    print(f"  🔧 调用工具：{tool}({json.dumps(inputs, ensure_ascii=False)})")
    result_str = dispatch_tool(tool, inputs)
    result = json.loads(result_str)

    # 精简打印（截断长字段）
    print(f"  📋 工具返回：")
    _pretty_print(result, indent=4)
    print()
    return result_str


def _pretty_print(obj, indent=0):
    """递归打印 dict/list，截断过长字符串"""
    prefix = " " * indent
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                print(f"{prefix}{k}:")
                _pretty_print(v, indent + 2)
            else:
                v_str = str(v)
                if len(v_str) > 120:
                    v_str = v_str[:117] + "..."
                print(f"{prefix}{k}: {v_str}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                _pretty_print(item, indent)
                print()
            else:
                print(f"{prefix}- {item}")
    else:
        print(f"{prefix}{obj}")


# =============================================================================
# 方式 B：接入 Anthropic API 的真实 Agent 循环
# =============================================================================

def run_api_agent(user_task: str = None):
    """
    使用 Anthropic API 运行真实的 Agent 循环。

    Agent 会自主决定调用哪些工具、调用多少次，直到完成任务。

    需要环境变量：ANTHROPIC_API_KEY
    """
    try:
        import anthropic
    except ImportError:
        print("❌  请先安装 anthropic SDK：pip install anthropic")
        return

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("❌  请设置环境变量 ANTHROPIC_API_KEY")
        return

    client = anthropic.Anthropic(api_key=api_key)

    if user_task is None:
        user_task = (
            f"请帮我分析数据文件 {DATA_FILE}，"
            "了解数据结构后，用 char 分词方式统计每条记录 content 字段的 token 数，"
            "最后告诉我统计结果的摘要（总记录数、平均 token 数等）。"
        )

    print("=" * 65)
    print("  方式 B：Anthropic API 真实 Agent 循环")
    print("=" * 65)
    print(f"用户任务：{user_task}")
    print()

    messages = [{"role": "user", "content": user_task}]
    turn = 0

    # ── Agent 循环 ────────────────────────────────────────────────────────────
    while True:
        turn += 1
        print(f"── Agent Turn {turn} " + "─" * 45)

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            tools=FUNCTION_TOOLS,       # ← 传入所有 7 个 skills
            messages=messages,
        )

        print(f"  stop_reason: {response.stop_reason}")

        # 收集所有工具调用和文本回复
        tool_uses = []
        text_blocks = []

        for block in response.content:
            if block.type == "tool_use":
                tool_uses.append(block)
                print(f"  🔧 调用工具：{block.name}({json.dumps(block.input, ensure_ascii=False)[:100]}...)")
            elif block.type == "text" and block.text:
                text_blocks.append(block.text)

        if text_blocks:
            print(f"  💬 Agent 回复：{text_blocks[0][:200]}{'...' if len(text_blocks[0]) > 200 else ''}")

        # 将 Assistant 消息加入对话历史
        messages.append({"role": "assistant", "content": response.content})

        # 若没有工具调用（stop_reason=end_turn），Agent 完成任务
        if response.stop_reason == "end_turn" or not tool_uses:
            print("\n✅  Agent 任务完成！")
            if text_blocks:
                print("\n最终回复：")
                print(text_blocks[-1])
            break

        # 执行所有工具调用，构建 tool_result 列表
        tool_results = []
        for tool_use_block in tool_uses:
            result_content = dispatch_tool(tool_use_block.name, tool_use_block.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use_block.id,
                "content": result_content,
            })
            print(f"  📋 {tool_use_block.name} 返回：{result_content[:150]}...")

        # 将工具结果作为 user 消息回传
        messages.append({"role": "user", "content": tool_results})
        print()


# =============================================================================
# 辅助：打印所有可用工具摘要（帮助开发者快速了解 Skills 层）
# =============================================================================

def print_tools_overview():
    """打印所有 7 个工具的名称和描述（帮助开发者集成时快速了解）"""
    print("=" * 65)
    print("  Skills 层工具概览")
    print("=" * 65)
    for tool in FUNCTION_TOOLS:
        required = tool["input_schema"].get("required", [])
        print(f"  [{tool['name']}]")
        # 取描述的第一句话
        desc_first = tool["description"].split("。")[0] + "。"
        print(f"    {desc_first}")
        if required:
            print(f"    必填参数: {required}")
        print()

    print(f"完整 JSON 定义位于：skills/function_tools.json（Anthropic 格式）")
    print(f"                    skills/function_tools_openai.json（OpenAI 格式）")
    print()


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    use_api = "--api" in sys.argv

    if not os.path.exists(DATA_FILE):
        print(f"[错误] 数据文件不存在: {DATA_FILE}")
        sys.exit(1)

    # 先打印工具概览
    print_tools_overview()

    if use_api:
        # 方式 B：真实 API Agent 循环
        run_api_agent()
    else:
        # 方式 A：模拟 Agent 循环（无需 API Key）
        run_simulated_agent()

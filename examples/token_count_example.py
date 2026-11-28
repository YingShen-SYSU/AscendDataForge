#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本 Token 统计完整流程示例

演示从 JSON 文件读取文本数据，经过流水线处理，
统计每条记录的 token 数量，并输出详细统计报告。

运行方式:
    cd /mnt/c/WorkSpace/data_preprocess
    python examples/token_count_example.py
"""

# 必须在导入其他模块之前设置编码（特别是 Windows）
import sys
import os

if sys.platform == 'win32':
    # stdout/stderr 编码须在所有 import 之前内联修复（避免破坏 PyCharm 包装器）
    for _stream_attr in ('stdout', 'stderr'):
        _s = getattr(sys, _stream_attr)
        try:
            if hasattr(_s, 'reconfigure'):
                _s.reconfigure(encoding='utf-8', errors='replace')
            elif hasattr(_s, 'buffer'):
                import io
                setattr(sys, _stream_attr,
                        io.TextIOWrapper(_s.buffer, encoding='utf-8', errors='replace'))
        except Exception:
            pass

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# logging monkey-patch 须在 Ray 相关 import 之前调用（windows_compat 仅依赖标准库）
from multimodal_data_processor.utils.windows_compat import patch_windows_unicode_logging
patch_windows_unicode_logging()

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.operations.loading import TextLoadingOperation
from multimodal_data_processor.operations.mapping import TokenCountMappingOperation
from multimodal_data_processor.checkpoint.checkpoint_models import CheckpointConfig
from multimodal_data_processor.core.config.config import ResourcesConfig, PipelineConfiguration
# 示例脚本不需要 checkpoint，禁用以避免 raw_ds.count() 触发额外的 Ray 执行
_NO_CHECKPOINT = CheckpointConfig(enabled=False)


# ──────────────────────────────────────────────
# 数据路径（相对于项目根目录）
# ──────────────────────────────────────────────
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "token_count_sample.json")


def example_whitespace_tokenizer():
    """
    示例 1：使用空白字符分词（默认，无额外依赖）

    流程：加载 JSON → 统计 token（按空格分词）→ 同时统计字符数
    """
    print("=" * 60)
    print("示例：配置 NPU 资源使用")
    print("=" * 60)

    # 配置资源，包括NPU
    resources_config = ResourcesConfig(
        cpu=1,  # CPU核心数
        gpu=0,  # GPU数量
        npu=1,  # NPU数量（如果系统有NPU设备且需要使用）
        memory="1GB",  # 内存大小
        adaptive_scheduling=False  # 是否启用自适应资源调度
    )

    # 创建完整的流水线配置
    pipeline_config = PipelineConfiguration(
        resources=resources_config
    )

    # 初始化流水线时传入配置
    pipeline = MultimodalPipeline(
        config=pipeline_config,
        enable_tracking=False,
        checkpoint_config=_NO_CHECKPOINT
    )

    print("=" * 60)
    print("示例 1：空白字符分词（whitespace）")
    print("=" * 60)

    pipeline = MultimodalPipeline(enable_tracking=False, checkpoint_config=_NO_CHECKPOINT)

    # 步骤 1：加载文本数据
    pipeline.add_operation(TextLoadingOperation({
        "data_paths": [DATA_FILE]
    }))

    # 步骤 2：统计 token 数量
    pipeline.add_operation(TokenCountMappingOperation({
        "text_field": "content",          # 待统计的文本字段
        "token_count_field": "token_count",  # token 数写入字段
        "char_count_field": "char_count",    # 字符数写入字段（可选）
        "tokenizer": "whitespace",           # 按空白字符分词
        "print_stats": True,                 # 打印统计摘要
    }))

    result = pipeline.run()
    _show_records(result, fields=["id", "title", "token_count", "char_count"])
    pipeline.cleanup()  # 清理资源
    return result


def example_char_tokenizer():
    """
    示例 2：按字符计数（适合中文等无空格语言）

    流程：加载 JSON → 按字符统计 token
    """
    print("=" * 60)
    print("示例 2：字符计数（char）")
    print("=" * 60)

    pipeline = MultimodalPipeline(enable_tracking=False, checkpoint_config=_NO_CHECKPOINT)

    pipeline.add_operation(TextLoadingOperation({
        "data_paths": [DATA_FILE]
    }))

    pipeline.add_operation(TokenCountMappingOperation({
        "text_field": "content",
        "token_count_field": "char_token_count",
        "tokenizer": "char",
        "print_stats": True,
    }))

    result = pipeline.run()
    _show_records(result, fields=["id", "title", "char_token_count"])
    pipeline.cleanup()  # 清理资源
    return result


def example_tiktoken_tokenizer():
    """
    示例 3：使用 tiktoken（OpenAI BPE 编码）

    需要安装：pip install tiktoken
    未安装时自动回退到空白字符分词。

    流程：加载 JSON → 使用 cl100k_base 编码统计 token（GPT-3.5/4 同款编码）
    """
    print("=" * 60)
    print("示例 3：tiktoken 编码（cl100k_base，兼容 GPT-3.5/4）")
    print("=" * 60)

    pipeline = MultimodalPipeline(enable_tracking=False, checkpoint_config=_NO_CHECKPOINT)

    pipeline.add_operation(TextLoadingOperation({
        "data_paths": [DATA_FILE]
    }))

    pipeline.add_operation(TokenCountMappingOperation({
        "text_field": "content",
        "token_count_field": "tiktoken_count",
        "tokenizer": "tiktoken",
        "model_name": "cl100k_base",   # tiktoken 编码名称
        "print_stats": True,
    }))

    result = pipeline.run()
    _show_records(result, fields=["id", "title", "tiktoken_count"])
    pipeline.cleanup()  # 清理资源
    return result


def example_string_based_registration():
    """
    示例 4：通过字符串名称使用注册的算子

    展示如何通过字符串 'token_count_mapping' 在流水线中引用算子，
    适用于配置文件驱动的场景。
    """
    print("=" * 60)
    print("示例 4：通过字符串名称使用算子（配置驱动方式）")
    print("=" * 60)

    pipeline = MultimodalPipeline(enable_tracking=False, checkpoint_config=_NO_CHECKPOINT)

    pipeline.add_operation("text_loading", {
        "data_paths": [DATA_FILE]
    })

    pipeline.add_operation("token_count_mapping", {
        "text_field": "content",
        "token_count_field": "ws_tokens",
        "char_count_field": "chars",
        "tokenizer": "whitespace",
        "print_stats": True,
    })

    result = pipeline.run()
    _show_records(result, fields=["id", "title", "ws_tokens", "chars"])
    pipeline.cleanup()  # 清理资源
    return result


# ──────────────────────────────────────────────
# 辅助：打印记录
# ──────────────────────────────────────────────

def _show_records(dataset, fields=None):
    """打印数据集前几条记录的指定字段。"""
    try:
        rows = dataset.dataset.take_all()
        print(f"\n  共 {len(rows)} 条记录，各字段明细：")
        for row in rows:
            if fields:
                display = {k: row.get(k) for k in fields if k in row}
            else:
                display = row
            # 截断过长字段值
            for k, v in display.items():
                if isinstance(v, str) and len(v) > 40:
                    display[k] = v[:37] + "..."
            print(f"    {display}")
        print()
    except Exception as exc:
        print(f"  [警告] 无法展示记录详情: {exc}\n")


# ──────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n多模态数据处理框架 — 文本 Token 统计示例\n")

    if not os.path.exists(DATA_FILE):
        print(f"[错误] 数据文件不存在: {DATA_FILE}")
        sys.exit(1)
    try:
        example_whitespace_tokenizer()
        example_char_tokenizer()
        example_tiktoken_tokenizer()
        example_string_based_registration()
        print("所有示例执行完毕！")
    except Exception as exc:
        import traceback
        print(f"\n[错误] 执行异常: {exc}")
        traceback.print_exc()
        sys.exit(1)

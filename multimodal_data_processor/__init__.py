"""
多模态数据处理器包初始化
"""

# 导入核心模块
from .core import *

# 导入工具模块
from .utils.io.data_loader_factory import DataLoaderFactory
from .utils.io.data_saver_factory import DataSaverFactory

# 导入追踪模块
from . import tracking

# 导入检查点模块
from . import checkpoint

# 导入扩展模块（方向一、五、六、七）
from . import quality
from . import experiments
from . import autopipeline

__all__ = [
    # 核心类
    'MultimodalDataset',
    'MultimodalPipeline',
    'DAGPipeline',
    'Operation',
    'OperationRegistry',
    'register_operation',
    # 数据集辅助类
    'DataValidationConfig',
    'ValidationResult',
    # 配置类
    'PipelineConfiguration',
    'GlobalConfig',
    'OperationConfig',
    'PipelineConfig',
    'DataConfig',
    'ResourcesConfig',
    # 工具类
    'DataLoaderFactory',
    'DataSaverFactory',
    # 方向一：数据质量评估
    'quality',
    # 方向六：实验管理
    'experiments',
    # 方向七：AutoPipeline
    'autopipeline',
    # 插件接口
    'pipeline_plugin',
]

# 操作注册表懒加载单例：首次 create_operation() 时自动初始化
# 无需显式调用 register_default_operations()

__version__ = "0.2.0"
__author__ = "Multimodal Processing Framework"

# ─────────────────────────────────────────────────────────────────────────────
# 全局日志配置
# ─────────────────────────────────────────────────────────────────────────────

import logging
import sys

def _configure_logging():
    """基于 GlobalConfig.logging_level 统一配置日志（仅配置根 logger一次）。"""
    level_str = "INFO"
    try:
        import os
        config_path = os.environ.get("MDP_CONFIG", "config/global.yaml")
        if os.path.exists(config_path):
            with open(config_path) as f:
                import yaml
                cfg = yaml.safe_load(f)
                level_str = cfg.get("global", {}).get("logging_level", "INFO")
    except Exception:
        pass

    logging.basicConfig(
        level=getattr(logging, level_str.upper(), logging.INFO),
        format="[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

_configure_logging()
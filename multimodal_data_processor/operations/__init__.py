"""
操作模块初始化
"""

# Import specific operation modules
from . import (
    loading,
    saving,
    cleaning,
    filtering,
    augmentation,
    formatting,
    generation,
    deduplication,
    selection,
    aggregation,  # 新增聚合操作模块
    grouping,     # 新增分组操作模块
    mapping,      # 新增映射操作模块
    common        # 新增通用操作模块
)

# Import all operation classes
from .loading import *
from .saving import *
from .cleaning import *
from .filtering import *
from .augmentation import *
from .formatting import *
from .generation import *
from .deduplication import *
from .selection import *
from .aggregation import *
from .grouping import *
from .mapping import *
from .common import *

__all__ = [
    'loading',
    'saving',
    'cleaning',
    'filtering',
    'augmentation',
    'formatting',
    'generation',
    'deduplication',
    'selection',
    'aggregation',  # 导出聚合操作模块
    'grouping',     # 导出分组操作模块
    'mapping',      # 导出映射操作模块
    'common'        # 导出通用操作模块
]
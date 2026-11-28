"""
测试辅助模块 - 提供ray相关的辅助函数
"""
import pytest
import sys
import os

# 尝试导入ray，如果失败则返回None
try:
    import ray
    HAS_RAY = True
except ImportError:
    ray = None
    HAS_RAY = False


def skip_if_no_ray(reason="Ray is not installed"):
    """装饰器：如果ray不可用则跳过测试"""
    def decorator(func):
        if not HAS_RAY:
            return pytest.mark.skip(reason=reason)(func)
        return func
    return decorator


def get_ray():
    """获取ray模块"""
    return ray


def is_ray_available():
    """检查ray是否可用"""
    return HAS_RAY

"""
测试配置文件 - pytest配置
"""
import pytest
import sys
import os

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入ray，如果失败则跳过需要ray的测试
try:
    import ray
    HAS_RAY = True
except ImportError:
    HAS_RAY = False


def pytest_configure(config):
    """Pytest配置钩子"""
    if not HAS_RAY:
        config.addinivalue_line(
            "markers", "requires_ray: 需要ray运行的测试"
        )


@pytest.fixture(scope="session")
def require_ray():
    """如果ray不可用则跳过测试"""
    if not HAS_RAY:
        pytest.skip("Ray is not installed", allow_module_level=True)
    return True


@pytest.fixture(scope="session", autouse=True)
def init_ray():
    """初始化Ray（如果尚未初始化）"""
    if not HAS_RAY:
        yield
        return
    
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, num_cpus=2)
    yield
    # 测试结束后关闭Ray
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture
def sample_json_path(tmp_path):
    """创建示例JSON文件"""
    import json
    data = [
        {"id": 1, "text": "Hello world", "category": "A"},
        {"id": 2, "text": "Test data", "category": "B"},
        {"id": 3, "text": "Sample text", "category": "A"}
    ]
    file_path = tmp_path / "sample.json"
    with open(file_path, 'w') as f:
        json.dump(data, f)
    return str(file_path)


@pytest.fixture
def sample_jsonl_path(tmp_path):
    """创建示例JSONL文件"""
    import json
    data = [
        {"id": 1, "text": "Line 1"},
        {"id": 2, "text": "Line 2"},
        {"id": 3, "text": "Line 3"}
    ]
    file_path = tmp_path / "sample.jsonl"
    with open(file_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    return str(file_path)


@pytest.fixture
def sample_csv_path(tmp_path):
    """创建示例CSV文件"""
    import csv
    data = [
        {"id": 1, "name": "Alice", "age": "25"},
        {"id": 2, "name": "Bob", "age": "30"},
        {"id": 3, "name": "Charlie", "age": "35"}
    ]
    file_path = tmp_path / "sample.csv"
    with open(file_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "age"])
        writer.writeheader()
        writer.writerows(data)
    return str(file_path)

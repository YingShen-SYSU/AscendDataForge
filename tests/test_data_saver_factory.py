"""
测试模块 - DataSaverFactory类测试
"""
import pytest
import os

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    ray = None
    HAS_RAY = False
    pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")

from multimodal_data_processor.utils.io.data_saver_factory import DataSaverFactory


class TestDataSaverFactoryDetectFormat:
    """测试detect_format_from_path方法"""

    def test_detect_json_format(self):
        """测试检测JSON格式"""
        assert DataSaverFactory.detect_format_from_path("data.json") == "json"
        assert DataSaverFactory.detect_format_from_path("output.jsonl") == "json"

    def test_detect_parquet_format(self):
        """测试检测Parquet格式"""
        assert DataSaverFactory.detect_format_from_path("data.parquet") == "parquet"

    def test_detect_csv_format(self):
        """测试检测CSV格式"""
        assert DataSaverFactory.detect_format_from_path("data.csv") == "csv"

    def test_detect_text_format(self):
        """测试检测文本格式"""
        assert DataSaverFactory.detect_format_from_path("data.txt") == "text"

    def test_detect_default_format(self):
        """测试默认格式"""
        assert DataSaverFactory.detect_format_from_path("data.xyz") == "json"


class TestDataSaverFactorySaveDataset:
    """测试save_dataset方法"""

    @pytest.mark.skip(reason="Ray+pandas compatibility issue")
    def test_save_as_json(self, tmp_path):
        """测试保存为JSON"""
        ray_ds = ray.data.from_items([{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}])
        output_path = str(tmp_path / "output.json")
        
        DataSaverFactory.save_dataset(ray_ds, output_path)
        
        assert os.path.exists(output_path)

    def test_save_as_csv(self, tmp_path):
        """测试保存为CSV"""
        ray_ds = ray.data.from_items([{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}])
        output_path = str(tmp_path / "output.csv")
        
        DataSaverFactory.save_dataset(ray_ds, output_path)
        
        assert os.path.exists(output_path)

    @pytest.mark.skip(reason="Ray+pandas compatibility issue")
    def test_save_creates_output_directory(self, tmp_path):
        """测试保存时创建输出目录"""
        ray_ds = ray.data.from_items([{"id": 1}])
        output_path = str(tmp_path / "subdir" / "output.json")
        
        DataSaverFactory.save_dataset(ray_ds, output_path)
        
        assert os.path.exists(output_path)


class TestDataSaverFactoryGetSupportedFormats:
    """测试get_supported_formats方法"""

    def test_get_supported_formats(self):
        """测试获取支持的格式"""
        formats = DataSaverFactory.get_supported_formats()
        
        assert isinstance(formats, list)
        assert "json" in formats
        assert "parquet" in formats
        assert "csv" in formats

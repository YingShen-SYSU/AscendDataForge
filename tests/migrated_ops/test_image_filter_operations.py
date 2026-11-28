"""
测试迁移的图像Filter算子
"""
import pytest
import sys
import os

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multimodal_data_processor.core.dataset import MultimodalDataset
from multimodal_data_processor.tracking.tracking import OperationType

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    HAS_RAY = False
    pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")


class TestImageAspectRatioFilterOperation:
    """测试ImageAspectRatioFilterOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.filtering import ImageAspectRatioFilterOperation
        assert ImageAspectRatioFilterOperation.operation_type == OperationType.FILTERING

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.filtering import ImageAspectRatioFilterOperation
        assert "params" in ImageAspectRatioFilterOperation.PARAMS_SCHEMA
        assert "image_key" in ImageAspectRatioFilterOperation.PARAMS_SCHEMA["params"]
        assert "min_ratio" in ImageAspectRatioFilterOperation.PARAMS_SCHEMA["params"]
        assert "max_ratio" in ImageAspectRatioFilterOperation.PARAMS_SCHEMA["params"]
        assert "any_or_all" in ImageAspectRatioFilterOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.filtering import ImageAspectRatioFilterOperation
        op = ImageAspectRatioFilterOperation({})
        assert op.params.get("image_key") == "image_path"
        assert op.params.get("min_ratio") == 0.333
        assert op.params.get("max_ratio") == 3.0
        assert op.params.get("any_or_all") == "any"

    def test_invalid_any_or_all(self):
        """测试无效的any_or_all参数"""
        from multimodal_data_processor.operations.filtering import ImageAspectRatioFilterOperation
        
        with pytest.raises(ValueError, match="any_or_all parameter must be"):
            ImageAspectRatioFilterOperation({"any_or_all": "invalid"})


class TestImageNsfwFilterOperation:
    """测试ImageNsfwFilterOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.filtering import ImageNsfwFilterOperation
        assert ImageNsfwFilterOperation.operation_type == OperationType.FILTERING

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.filtering import ImageNsfwFilterOperation
        assert "params" in ImageNsfwFilterOperation.PARAMS_SCHEMA
        assert "image_key" in ImageNsfwFilterOperation.PARAMS_SCHEMA["params"]
        assert "threshold" in ImageNsfwFilterOperation.PARAMS_SCHEMA["params"]
        assert "model_path" in ImageNsfwFilterOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.filtering import ImageNsfwFilterOperation
        op = ImageNsfwFilterOperation({})
        assert op.params.get("image_key") == "image_path"
        assert op.params.get("threshold") == 0.5
        assert op.params.get("model_path") == "Falconsai/nsfw_image_detection"


class TestImageSizeFilterOperation:
    """测试ImageSizeFilterOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.filtering import ImageSizeFilterOperation
        assert ImageSizeFilterOperation.operation_type == OperationType.FILTERING

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.filtering import ImageSizeFilterOperation
        assert "params" in ImageSizeFilterOperation.PARAMS_SCHEMA
        assert "image_key" in ImageSizeFilterOperation.PARAMS_SCHEMA["params"]
        assert "min_size" in ImageSizeFilterOperation.PARAMS_SCHEMA["params"]
        assert "max_size" in ImageSizeFilterOperation.PARAMS_SCHEMA["params"]
        assert "size_unit" in ImageSizeFilterOperation.PARAMS_SCHEMA["params"]
        assert "any_or_all" in ImageSizeFilterOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.filtering import ImageSizeFilterOperation
        op = ImageSizeFilterOperation({})
        assert op.params.get("image_key") == "image_path"
        assert op.params.get("min_size") == 0
        assert op.params.get("size_unit") == "bytes"
        assert op.params.get("any_or_all") == "any"

    def test_unit_multipliers(self):
        """测试单位换算"""
        from multimodal_data_processor.operations.filtering import ImageSizeFilterOperation
        
        assert ImageSizeFilterOperation.UNIT_MULTIPLIERS["bytes"] == 1
        assert ImageSizeFilterOperation.UNIT_MULTIPLIERS["kb"] == 1024
        assert ImageSizeFilterOperation.UNIT_MULTIPLIERS["mb"] == 1024 ** 2

    def test_invalid_size_unit(self):
        """测试无效的单位"""
        from multimodal_data_processor.operations.filtering import ImageSizeFilterOperation
        
        with pytest.raises(ValueError, match="Unsupported size unit"):
            ImageSizeFilterOperation({"size_unit": "invalid"})

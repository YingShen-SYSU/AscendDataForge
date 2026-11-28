"""
测试迁移的视频Augmentation算子
"""
import pytest
import sys
import os

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    HAS_RAY = False

pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")

if HAS_RAY:
    from multimodal_data_processor.core.dataset import MultimodalDataset
    from multimodal_data_processor.tracking.tracking import OperationType


class TestVideoResizeAspectRatioOperation:
    """测试VideoResizeAspectRatioOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation
        assert VideoResizeAspectRatioOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation
        assert "params" in VideoResizeAspectRatioOperation.PARAMS_SCHEMA
        assert "video_key" in VideoResizeAspectRatioOperation.PARAMS_SCHEMA["params"]
        assert "output_key" in VideoResizeAspectRatioOperation.PARAMS_SCHEMA["params"]
        assert "output_folder" in VideoResizeAspectRatioOperation.PARAMS_SCHEMA["params"]
        assert "target_aspect_ratio_range" in VideoResizeAspectRatioOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation
        op = VideoResizeAspectRatioOperation({})
        assert op.params.get("video_key") == "video_path"
        assert op.params.get("output_key") == "output_video_path"
        assert op.params.get("output_folder") == "./output/videos/"
        assert op.params.get("target_aspect_ratio_range") == [1.7, 1.9]

    def test_custom_params(self):
        """测试自定义参数"""
        from multimodal_data_processor.operations.augmentation import VideoResizeAspectRatioOperation
        op = VideoResizeAspectRatioOperation({
            "video_key": "my_video",
            "output_key": "resized_video",
            "output_folder": "./custom/output/",
            "target_aspect_ratio_range": [1.6, 1.8]
        })
        assert op.params.get("video_key") == "my_video"
        assert op.params.get("output_key") == "resized_video"
        assert op.params.get("output_folder") == "./custom/output/"
        assert op.params.get("target_aspect_ratio_range") == [1.6, 1.8]

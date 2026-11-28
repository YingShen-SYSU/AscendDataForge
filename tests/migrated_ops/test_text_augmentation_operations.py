"""
测试迁移的文本Augmentation算子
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


@pytest.fixture
def sample_text_dataset():
    """创建示例文本数据集"""
    if not HAS_RAY:
        pytest.skip("Ray is not installed")
    
    data = [
        {"id": 1, "text": "Hello world, this is a test.", "output_text": ""},
        {"id": 2, "text": "The quick brown fox jumps!!! Over the lazy dog...", "output_text": ""},
        {"id": 3, "text": "I am running and testing.", "output_text": ""},
    ]
    ds = ray.data.from_items(data)
    return MultimodalDataset(dataset=ds)


class TestRandomNounAugmentationOperation:
    """测试RandomNounAugmentationOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import RandomNounAugmentationOperation
        assert RandomNounAugmentationOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import RandomNounAugmentationOperation
        assert "params" in RandomNounAugmentationOperation.PARAMS_SCHEMA
        assert "text_key" in RandomNounAugmentationOperation.PARAMS_SCHEMA["params"]
        assert "replacement_prob" in RandomNounAugmentationOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import RandomNounAugmentationOperation
        op = RandomNounAugmentationOperation({})
        assert op.params.get("text_key") == "text"
        assert op.params.get("replacement_prob") == 0.5


class TestRemoveRepetitionsPunctuationOperation:
    """测试RemoveRepetitionsPunctuationOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import RemoveRepetitionsPunctuationOperation
        assert RemoveRepetitionsPunctuationOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import RemoveRepetitionsPunctuationOperation
        assert "params" in RemoveRepetitionsPunctuationOperation.PARAMS_SCHEMA
        assert "text_key" in RemoveRepetitionsPunctuationOperation.PARAMS_SCHEMA["params"]
        assert "keep_repeat_char" in RemoveRepetitionsPunctuationOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import RemoveRepetitionsPunctuationOperation
        op = RemoveRepetitionsPunctuationOperation({})
        assert op.params.get("text_key") == "text"
        assert op.params.get("keep_repeat_char") == 2

    def test_remove_repetitions(self, sample_text_dataset):
        """测试移除重复标点"""
        from multimodal_data_processor.operations.augmentation import RemoveRepetitionsPunctuationOperation
        
        op = RemoveRepetitionsPunctuationOperation({
            "text_key": "text"
        })
        
        result = op.execute(sample_text_dataset)
        assert isinstance(result, MultimodalDataset)


class TestRemoveStopwordsOperation:
    """测试RemoveStopwordsOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import RemoveStopwordsOperation
        assert RemoveStopwordsOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import RemoveStopwordsOperation
        assert "params" in RemoveStopwordsOperation.PARAMS_SCHEMA
        assert "text_key" in RemoveStopwordsOperation.PARAMS_SCHEMA["params"]
        assert "custom_stopwords" in RemoveStopwordsOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import RemoveStopwordsOperation
        op = RemoveStopwordsOperation({})
        assert op.params.get("text_key") == "text"
        assert op.params.get("custom_stopwords") == []


class TestSpellingCorrectionOperation:
    """测试SpellingCorrectionOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import SpellingCorrectionOperation
        assert SpellingCorrectionOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import SpellingCorrectionOperation
        assert "params" in SpellingCorrectionOperation.PARAMS_SCHEMA
        assert "text_key" in SpellingCorrectionOperation.PARAMS_SCHEMA["params"]
        assert "max_edit_distance" in SpellingCorrectionOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import SpellingCorrectionOperation
        op = SpellingCorrectionOperation({})
        assert op.params.get("text_key") == "text"
        assert op.params.get("max_edit_distance") == 2


class TestStemmingLemmatizationOperation:
    """测试StemmingLemmatizationOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import StemmingLemmatizationOperation
        assert StemmingLemmatizationOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import StemmingLemmatizationOperation
        assert "params" in StemmingLemmatizationOperation.PARAMS_SCHEMA
        assert "text_key" in StemmingLemmatizationOperation.PARAMS_SCHEMA["params"]
        assert "mode" in StemmingLemmatizationOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import StemmingLemmatizationOperation
        op = StemmingLemmatizationOperation({})
        assert op.params.get("text_key") == "text"
        assert op.params.get("mode") == "stem"

    def test_stem_mode(self, sample_text_dataset):
        """测试词干提取模式"""
        from multimodal_data_processor.operations.augmentation import StemmingLemmatizationOperation
        
        op = StemmingLemmatizationOperation({
            "text_key": "text",
            "mode": "stem"
        })
        
        result = op.execute(sample_text_dataset)
        assert isinstance(result, MultimodalDataset)


class TestTextNormalizationOperation:
    """测试TextNormalizationOperation"""

    def test_operation_type(self):
        """测试操作类型"""
        from multimodal_data_processor.operations.augmentation import TextNormalizationOperation
        assert TextNormalizationOperation.operation_type == OperationType.AUGMENTATION

    def test_params_schema(self):
        """测试参数schema"""
        from multimodal_data_processor.operations.augmentation import TextNormalizationOperation
        assert "params" in TextNormalizationOperation.PARAMS_SCHEMA
        assert "text_key" in TextNormalizationOperation.PARAMS_SCHEMA["params"]

    def test_default_params(self):
        """测试默认参数"""
        from multimodal_data_processor.operations.augmentation import TextNormalizationOperation
        op = TextNormalizationOperation({})
        assert op.params.get("text_key") == "text"

    def test_normalize_date(self):
        """测试日期标准化"""
        from multimodal_data_processor.operations.augmentation import TextNormalizationOperation
        
        if not HAS_RAY:
            pytest.skip("Ray is not installed")
        
        data = [
            {"id": 1, "text": "Meeting on 12/25/2023 and January 15, 2024. Price: $50"},
        ]
        ds = ray.data.from_items(data)
        dataset = MultimodalDataset(dataset=ds)
        
        op = TextNormalizationOperation({"text_key": "text"})
        result = op.execute(dataset)
        
        assert isinstance(result, MultimodalDataset)

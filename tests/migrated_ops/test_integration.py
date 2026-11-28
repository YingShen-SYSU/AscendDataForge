"""
迁移算子集成测试
测试迁移的算子在Pipeline中的使用
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    HAS_RAY = False
    pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")


@pytest.fixture
def sample_dataset():
    """创建示例数据集"""
    if not HAS_RAY:
        pytest.skip("Ray is not installed")
    
    from multimodal_data_processor.core.dataset import MultimodalDataset
    
    data = [
        {"id": 1, "text": "Hello world, this is a test sentence.", "category": "A"},
        {"id": 2, "text": "Another example with special chars: <>", "category": "B"},
        {"id": 3, "text": "Short text.", "category": "A"},
        {"id": 4, "text": "A very long sentence with many words to test filtering.", "category": "C"},
    ]
    ds = ray.data.from_items(data)
    return MultimodalDataset(dataset=ds)


class TestMigratedOperatorsInPipeline:
    """测试迁移算子在Pipeline中的集成"""

    def test_pipeline_can_create_operations(self):
        """测试Pipeline可以创建所有迁移的操作"""
        from multimodal_data_processor.core.pipeline import OperationRegistry
        
        operations_to_test = [
            ('blocklist_filter', {'blocklist': ['test'], 'text_key': 'text'}),
            ('special_char_filter', {'special_chars': ['<', '>'], 'text_key': 'text'}),
            ('text_normalization', {'text_key': 'text'}),
            ('remove_stopwords', {'text_key': 'text'}),
            ('image_aspect_ratio_filter', {'image_key': 'image_path'}),
            ('image_size_filter', {'image_key': 'image_path'}),
            ('video_qae_materialization', {'materialization_mode': 'JOINT_SYNTHESIS', 'use_llm_client': False}),
            ('video_consistency_revision', {'revision_mode': 'FIELD_ALIGN'}),
            ('video_quality_screening', {'quality_mode': 'RULE_FILTER'}),
        ]
        
        for op_name, params in operations_to_test:
            op = OperationRegistry.create_operation(op_name, params)
            assert op is not None, f"无法创建操作: {op_name}"
            print(f"  ✓ {op_name} 创建成功")

    def test_filter_operation_execution(self, sample_dataset):
        """测试Filter操作执行"""
        from multimodal_data_processor.operations.filtering import SpecialCharFilterOperation
        
        op = SpecialCharFilterOperation({
            'special_chars': ['<', '>'],
            'text_key': 'text'
        })
        
        result = op.execute(sample_dataset)
        from multimodal_data_processor.core.dataset import MultimodalDataset
        assert isinstance(result, MultimodalDataset)
        # 包含特殊字符的记录应该被过滤

    def test_augmentation_operation_execution(self, sample_dataset):
        """测试Augmentation操作执行"""
        from multimodal_data_processor.operations.augmentation import TextNormalizationOperation
        
        op = TextNormalizationOperation({
            'text_key': 'text'
        })
        
        result = op.execute(sample_dataset)
        from multimodal_data_processor.core.dataset import MultimodalDataset
        assert isinstance(result, MultimodalDataset)

    def test_operation_params_accessible(self):
        """测试操作参数可访问"""
        from multimodal_data_processor.operations.filtering import BlocklistFilterOperation
        
        op = BlocklistFilterOperation({
            'blocklist': ['spam', 'test'],
            'text_key': 'content',
            'max_hits': 1
        })
        
        params = op.get_params()
        assert params['blocklist'] == ['spam', 'test']
        assert params['text_key'] == 'content'
        assert params['max_hits'] == 1


class TestMigratedOperatorCompatibility:
    """测试迁移算子的兼容性"""

    def test_all_migrated_ops_have_operation_type(self):
        """测试所有迁移算子都有operation_type"""
        from multimodal_data_processor.core.pipeline import OperationRegistry
        from multimodal_data_processor.tracking.tracking import OperationType
        
        migrated_ops = [
            'bleu_sample_filter', 'blocklist_filter', 'cider_sample_filter',
            'mean_word_length_filter', 'ngram_sample_filter', 'special_char_filter',
            'image_aspect_ratio_filter', 'image_nsfw_filter', 'image_size_filter',
            'random_noun', 'remove_repetitions_punctuation', 'remove_stopwords',
            'spelling_correction', 'stemming_lemmatization', 'text_normalization',
            'image_canny', 'image_captioning', 'image_random_crop',
            'image_random_flip', 'video_resize_aspect_ratio'
        ]
        
        for op_name in migrated_ops:
            op_class = OperationRegistry.get_operation_class(op_name)
            assert op_class is not None, f"{op_name} 未注册"
            assert op_class.operation_type is not None, f"{op_name} 没有operation_type"
            assert isinstance(op_class.operation_type, OperationType), f"{op_name} 的operation_type类型错误"

    def test_all_migrated_ops_have_params_schema(self):
        """测试所有迁移算子都有PARAMS_SCHEMA"""
        from multimodal_data_processor.core.pipeline import OperationRegistry
        
        migrated_ops = [
            'bleu_sample_filter', 'blocklist_filter', 'cider_sample_filter',
            'mean_word_length_filter', 'ngram_sample_filter', 'special_char_filter',
            'image_aspect_ratio_filter', 'image_nsfw_filter', 'image_size_filter',
            'random_noun', 'remove_repetitions_punctuation', 'remove_stopwords',
            'spelling_correction', 'stemming_lemmatization', 'text_normalization',
            'image_canny', 'image_captioning', 'image_random_crop',
            'image_random_flip', 'video_resize_aspect_ratio'
        ]
        
        for op_name in migrated_ops:
            op_class = OperationRegistry.get_operation_class(op_name)
            assert hasattr(op_class, 'PARAMS_SCHEMA'), f"{op_name} 没有PARAMS_SCHEMA"
            assert 'params' in op_class.PARAMS_SCHEMA, f"{op_name}.PARAMS_SCHEMA 格式错误"

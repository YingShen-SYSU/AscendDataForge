"""
测试模块 - 操作测试
"""
import pytest

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    ray = None
    HAS_RAY = False
    pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")

from multimodal_data_processor.core.operation import Operation
from multimodal_data_processor.core.dataset import MultimodalDataset
from multimodal_data_processor.tracking.tracking import OperationType


class TestOperationBase:
    """测试Operation基类"""

    def test_operation_get_params(self):
        """测试获取参数"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation
        
        op = TextLoadingOperation({"data_paths": ["test.json"]})
        params = op.get_params()
        
        assert params == {"data_paths": ["test.json"]}

    def test_operation_set_params(self):
        """测试设置参数"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation

        op = TextLoadingOperation({"data_paths": []})
        op.set_params({"data_paths": ["test.json"]})

        assert op.params["data_paths"] == ["test.json"]

    def test_operation_repr(self):
        """测试操作表示"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation
        
        op = TextLoadingOperation({"data_paths": []})
        repr_str = repr(op)
        
        assert "TextLoadingOperation" in repr_str


class TestTextLoadingOperation:
    """测试TextLoadingOperation"""

    def test_execute_with_data_paths(self, sample_json_path):
        """测试带数据路径的执行"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation
        
        op = TextLoadingOperation({"data_paths": [sample_json_path]})
        result = op.execute(None)
        
        assert isinstance(result, MultimodalDataset)
        assert result.dataset.count() == 3

    def test_execute_without_data_paths_raises_error(self):
        """测试不带数据路径会抛出错误"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation

        op = TextLoadingOperation({"data_paths": []})

        with pytest.raises(ValueError, match="requires 'data_paths'"):
            op.execute(None)

    def test_execute_with_existing_dataset_returns_dataset(self):
        """测试已有数据集时返回原数据集"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation
        
        existing_ds = ray.data.from_items([{"id": 1}])
        existing = MultimodalDataset(dataset=existing_ds)
        
        op = TextLoadingOperation({"data_paths": []})
        result = op.execute(existing)
        
        assert result == existing


class TestMultimodalLoadingOperation:
    """测试MultiModalLoadingOperation"""

    def test_execute_with_data_paths(self, sample_json_path):
        """测试带数据路径的执行"""
        from multimodal_data_processor.operations.loading import MultiModalLoadingOperation
        
        op = MultiModalLoadingOperation({"data_paths": [sample_json_path]})
        result = op.execute(None)
        
        # 返回的是Ray Dataset，不是MultimodalDataset
        assert result is not None


class TestOperationTypes:
    """测试各种操作类型"""

    def test_loading_operation_type(self):
        """测试加载操作类型"""
        from multimodal_data_processor.operations.loading import TextLoadingOperation

        op = TextLoadingOperation({"data_paths": []})
        assert op.operation_type == OperationType.LOADING

    def test_cleaning_operation_type(self):
        """测试清洗操作类型"""
        from multimodal_data_processor.operations.cleaning import InvalidDataRemovalOperation
        
        op = InvalidDataRemovalOperation({})
        assert op.operation_type == OperationType.CLEANING

    def test_mapping_operation_type(self):
        """测试映射操作类型"""
        from multimodal_data_processor.operations.mapping import TextChunkMappingOperation
        
        op = TextChunkMappingOperation({})
        assert op.operation_type == OperationType.MAPPING

    def test_saving_operation_type(self):
        """测试保存操作类型"""
        from multimodal_data_processor.operations.saving import TextSavingOperation

        op = TextSavingOperation({"output_path": "./"})
        assert op.operation_type == OperationType.SAVING

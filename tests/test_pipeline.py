"""
测试模块 - MultimodalPipeline类测试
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

from multimodal_data_processor.core.pipeline import MultimodalPipeline
from multimodal_data_processor.core.operation import Operation
from multimodal_data_processor.core.dataset import MultimodalDataset
from multimodal_data_processor.tracking.tracking import OperationType


class TestMultimodalPipelineInit:
    """测试MultimodalPipeline初始化"""

    def test_init_default(self):
        """测试默认初始化"""
        pipeline = MultimodalPipeline()
        
        assert pipeline.config == {}
        assert pipeline.operations == []
        assert pipeline.enable_tracking is True

    def test_init_with_config_dict(self):
        """测试使用字典配置初始化"""
        config = {"pipeline": {"operations": []}}
        pipeline = MultimodalPipeline(config=config)
        
        assert pipeline.config == config

    def test_init_with_disable_tracking(self):
        """测试禁用追踪初始化"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        
        assert pipeline.enable_tracking is False
        assert pipeline.tracker is None


class TestOperationRegistry:
    """测试操作注册表"""

    def test_register_operation(self):
        """测试手动注册操作"""
        from multimodal_data_processor.core.operation_registry import OperationRegistry, register_operation
        
        @register_operation("test_op")
        class TestOperation(Operation):
            operation_type = OperationType.CLEANING
            
            def execute(self, dataset):
                return dataset
        
        # 验证操作已注册
        op_class = OperationRegistry.get_operation_class("test_op")
        assert op_class is not None
        
        # 清理
        OperationRegistry._operations.pop("test_op", None)

    def test_create_operation(self):
        """测试创建操作实例"""
        from multimodal_data_processor.core.pipeline import OperationRegistry
        
        op = OperationRegistry.create_operation("text_loading", {"data_paths": []})
        assert op is not None
        assert isinstance(op, Operation)

    def test_create_unknown_operation_raises_error(self):
        """测试创建未知操作会抛出异常"""
        from multimodal_data_processor.core.pipeline import OperationRegistry
        
        with pytest.raises(ValueError, match="Unknown operation"):
            OperationRegistry.create_operation("nonexistent_operation", {})


class TestPipelineAddOperation:
    """测试管道添加操作"""

    def test_add_operation_instance(self):
        """测试添加操作实例"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        from multimodal_data_processor.operations.loading import TextLoadingOperation
        
        op = TextLoadingOperation({"data_paths": ["./data/sample.json"]})
        pipeline.add_operation(op)
        
        assert len(pipeline.operations) == 1

    def test_add_operation_string(self):
        """测试通过字符串添加操作"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        
        pipeline.add_operation("text_loading", {"data_paths": []})
        
        assert len(pipeline.operations) == 1

    def test_add_invalid_operation_type_raises_error(self):
        """测试添加无效操作类型会抛出异常"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        
        with pytest.raises(ValueError, match="Invalid operation type"):
            pipeline.add_operation(123)


class TestPipelineRun:
    """测试管道运行"""

    def test_run_with_ray_dataset(self):
        """测试使用Ray Dataset运行"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        ray_ds = ray.data.from_items([{"id": 1}, {"id": 2}])
        
        result = pipeline.run(ray_ds)
        
        assert isinstance(result, MultimodalDataset)
        assert result.dataset.count() == 2

    def test_run_with_multimodal_dataset(self):
        """测试使用MultimodalDataset运行"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        ray_ds = ray.data.from_items([{"id": 1}])
        dataset = MultimodalDataset(dataset=ray_ds)
        
        result = pipeline.run(dataset)
        
        assert isinstance(result, MultimodalDataset)

    def test_run_with_invalid_dataset_type_raises_error(self):
        """测试无效数据集类型会抛出异常"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        
        with pytest.raises(ValueError, match="Invalid dataset type"):
            pipeline.run("invalid_dataset")


class TestPipelineOtherMethods:
    """测试管道的其他方法"""

    def test_get_tracking_report(self):
        """测试获取追踪报告"""
        pipeline = MultimodalPipeline(enable_tracking=True)
        
        report = pipeline.get_tracking_report()
        assert report is not None

    def test_list_checkpoints(self):
        """测试列出检查点"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        
        checkpoints = pipeline.list_checkpoints()
        assert isinstance(checkpoints, list)

    def test_cleanup(self):
        """测试清理资源"""
        pipeline = MultimodalPipeline(enable_tracking=False)
        
        # 应该正常清理
        pipeline.cleanup()

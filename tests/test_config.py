"""
测试模块 - 配置类测试
"""
import pytest
import os
import tempfile
import yaml
from multimodal_data_processor.core.config.config import (
    GlobalConfig,
    OperationConfig,
    PipelineConfig,
    DataConfig,
    ResourcesConfig,
    PipelineConfiguration
)


class TestGlobalConfig:
    """测试GlobalConfig类"""

    def test_default_config(self):
        """测试默认配置"""
        config = GlobalConfig()
        
        assert config.logging_level == "info"
        assert config.temp_dir == "/tmp"
        assert config.cache_dir == ".cache"

    def test_custom_config(self):
        """测试自定义配置"""
        config = GlobalConfig(
            logging_level="debug",
            temp_dir="/custom/temp",
            cache_dir="/custom/cache"
        )
        
        assert config.logging_level == "debug"
        assert config.temp_dir == "/custom/temp"
        assert config.cache_dir == "/custom/cache"


class TestOperationConfig:
    """测试OperationConfig类"""

    def test_valid_operation(self):
        """测试有效操作配置"""
        config = OperationConfig(name="text_loading", params={"data_paths": ["data.json"]})
        
        assert config.name == "text_loading"
        assert config.params == {"data_paths": ["data.json"]}

    def test_empty_name_raises_error(self):
        """测试空名称会抛出异常"""
        with pytest.raises(ValueError):
            OperationConfig(name="")

    def test_invalid_name_type_raises_error(self):
        """测试无效名称类型会抛出异常"""
        with pytest.raises(ValueError):
            OperationConfig(name=123)


class TestPipelineConfig:
    """测试PipelineConfig类"""

    def test_with_operations(self):
        """测试包含操作的配置"""
        config = PipelineConfig(
            operations=[
                OperationConfig(name="load", params={}),
                OperationConfig(name="filter", params={})
            ]
        )
        
        assert len(config.operations) == 2

    def test_empty_operations(self):
        """测试空操作列表"""
        config = PipelineConfig(operations=[])
        
        assert len(config.operations) == 0


class TestDataConfig:
    """测试DataConfig类"""

    def test_valid_config(self):
        """测试有效数据配置"""
        config = DataConfig(
            input_path="/input/data.json",
            output_path="/output/result.json",
            modalities=["text", "image"]
        )
        
        assert config.input_path == "/input/data.json"
        assert config.output_path == "/output/result.json"
        assert config.modalities == ["text", "image"]


class TestResourcesConfig:
    """测试ResourcesConfig类"""

    def test_default_config(self):
        """测试默认资源配置"""
        config = ResourcesConfig()
        
        assert config.gpu == 0
        assert config.cpu == 1
        assert config.memory == "4GB"

    def test_custom_config(self):
        """测试自定义资源配置"""
        config = ResourcesConfig(gpu=2, cpu=8, memory="16GB")
        
        assert config.gpu == 2
        assert config.cpu == 8
        assert config.memory == "16GB"


class TestPipelineConfiguration:
    """测试PipelineConfiguration类"""

    def test_from_dict(self):
        """测试从字典加载"""
        config_dict = {
            "pipeline": {
                "operations": [
                    {"name": "load", "params": {}}
                ]
            }
        }
        config = PipelineConfiguration.from_dict(config_dict)
        
        assert config is not None
        assert len(config.pipeline.operations) == 1

    def test_from_yaml(self, tmp_path):
        """测试从YAML文件加载"""
        yaml_content = {
            "pipeline": {
                "operations": [
                    {"name": "text_loading", "params": {"data_paths": ["data.json"]}}
                ]
            }
        }
        
        yaml_file = tmp_path / "config.yaml"
        with open(yaml_file, 'w') as f:
            yaml.dump(yaml_content, f)
        
        config = PipelineConfiguration.from_yaml(yaml_file)
        
        assert config is not None
        assert len(config.pipeline.operations) == 1

    def test_to_yaml(self, tmp_path):
        """测试保存到YAML文件"""
        config = PipelineConfiguration(
            pipeline=PipelineConfig(
                operations=[OperationConfig(name="load", params={})]
            )
        )
        
        yaml_file = tmp_path / "output.yaml"
        config.to_yaml(yaml_file)
        
        assert os.path.exists(yaml_file)

    def test_with_all_sections(self):
        """测试完整配置"""
        config_dict = {
            "global": {
                "logging_level": "debug",
                "temp_dir": "/tmp/test",
                "cache_dir": "/cache"
            },
            "pipeline": {
                "operations": [
                    {"name": "load", "params": {}},
                    {"name": "process", "params": {"batch_size": 32}}
                ]
            },
            "data": {
                "input_path": "/input",
                "output_path": "/output",
                "modalities": ["text"]
            },
            "resources": {
                "gpu": 1,
                "cpu": 4,
                "memory": "8GB"
            }
        }
        
        config = PipelineConfiguration.from_dict(config_dict)
        
        assert config.global_config.logging_level == "debug"
        assert config.global_config.temp_dir == "/tmp/test"
        assert config.data.input_path == "/input"
        assert config.resources.gpu == 1

    def test_with_global_config_alias(self):
        """测试global配置别名"""
        config_dict = {
            "global": {"logging_level": "warning"},
            "pipeline": {"operations": []}
        }
        
        config = PipelineConfiguration.from_dict(config_dict)
        
        assert config.global_config.logging_level == "warning"

# AscendDataForge 多模态数据处理框架

## 项目概述

AscendDataForge 是一个基于 Ray Data 分布式计算框架构建的多模态数据处理框架，支持对文本、图像、视频、音频等多种数据类型进行清洗、过滤、筛选、增强、格式化、去重和生成等处理。

## 技术栈

### 核心技术
- **Ray Data**: 分布式数据处理引擎，提供大规模数据并行处理能力
- **Pydantic**: 数据模型验证，确保数据类型和配置的准确性
- **PyYAML / jsonschema**: 配置文件处理，支持 YAML 和 JSON Schema 验证

### 数据处理
- **Pillow**: 图像处理
- **OpenCV**: 视频和图像处理
- **Librosa**: 音频处理
- **NumPy**: 数值计算

### 辅助工具
- **tqdm**: 进度条显示

## 功能模块

### 1. 数据加载 (Loading)
支持从多种数据源加载多模态数据，包括文本、图像、视频、音频等格式。

### 2. 数据清洗 (Cleaning)
- 无效数据移除
- 格式标准化
- 损坏数据修复

### 3. 数据过滤 (Filtering)
- **规则过滤**: 基于规则的质量过滤、特殊字符过滤、黑名单过滤
- **模型过滤**: 基于机器学习模型的内容过滤（如 NSFW 检测）
- **质量过滤**: 基于质量指标的数据过滤
- **采样过滤**: 支持 N-gram、CIDEr、BLEU 等指标的采样过滤

### 4. 数据增强 (Augmentation)
- **文本增强**: 文本规范化、词干提取/词形还原、拼写纠正、停用词移除、随机名词替换
- **图像增强**: 随机翻转、随机裁剪、边缘检测（Canny）、图像描述生成
- **视频增强**: 宽高比调整
- **音频增强**: 音频数据增强

### 5. 数据去重 (Deduplication)
- 精确去重
- 模糊匹配去重
- 基于相似度的去重

### 6. 数据生成 (Generation)
- 跨模态生成
- 合成数据生成
- 数据扩展

### 7. 数据格式化 (Formatting)
- 统一格式转换
- Schema 对齐
- 多源数据规范化

### 8. 数据保存 (Saving)
支持将处理后的数据保存为多种格式，包括文本、图像、视频、音频及多模态格式。

### 9. 数据选择 (Selection)
- 基于元数据的选择
- 基于特征的选择
- 基于语义相似度的选择

### 10. 数据分组 (Grouping)
- 基于键值的分组
- 朴素分组
- 逆向分组

### 11. 数据追踪 (Tracking)
- 数据流转追踪
- 报告生成
- 资源使用监控

### 12. 质量评估 (Quality)
- 质量指标计算
- 质量评估

### 13. 插件系统
支持通过插件机制扩展框架功能。

### 14. 检查点 (Checkpoint)
支持流水线执行过程中的检查点保存与恢复。

## 架构设计

### 核心组件
- **MultimodalDataset**: 多模态数据集封装
- **MultimodalPipeline**: 数据处理流水线
- **Operation**: 基础操作单元
- **OperationRegistry**: 操作注册表

### DAG 执行引擎
支持有向无环图（DAG）形式的操作编排，实现复杂的非线性处理流程。

### 自适应调度器
根据资源配置和资源历史自动优化任务调度。

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本使用

```python
from multimodal_data_processor import MultimodalDataset, MultimodalPipeline
from multimodal_data_processor.operations.loading import MultiModalLoadingOperation

# 创建数据集
dataset = MultimodalDataset(
    data_paths=["./data/sample.json"],
    modalities=["text", "image"]
)

# 创建流水线
pipeline = MultimodalPipeline()
pipeline.add_operation(MultiModalLoadingOperation({
    "data_paths": ["./data/sample.json"],
    "modalities": ["text", "image"]
}))

# 执行流水线
result = pipeline.run(dataset.read())
```

## 配置说明

框架使用 YAML 格式的配置文件，主要配置项包括：

- **PipelineConfig**: 流水线配置
- **DataConfig**: 数据源和格式配置
- **ResourcesConfig**: 资源分配配置
- **GlobalConfig**: 全局配置
- **OperationConfig**: 单个操作配置

## 扩展开发

框架支持通过以下方式扩展：

1. **自定义 Operation**: 继承基础 Operation 类实现自定义处理逻辑
2. **插件机制**: 通过插件系统注册新的处理能力
3. **调度器扩展**: 实现自定义的资源调度策略

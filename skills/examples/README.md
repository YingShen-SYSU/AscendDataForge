# AscendDataForge 示例目录

本目录包含多个 Pipeline 配置示例，展示不同场景下的数据处理能力。

## 示例列表

### 1. basic_pipeline.json
**基础文本处理 Pipeline**

演示最简单的文本数据处理流程：
- 加载 JSON 数据
- Token 统计
- 保存结果

**适用场景**: 入门学习，验证环境配置

---

### 2. image_processing.json
**图像处理 Pipeline**

演示图像数据的完整处理流程：
- 多模态数据加载
- 图像尺寸过滤
- 随机裁剪和翻转增强
- 保存处理后的图像

**适用场景**: 图像数据集预处理，数据增强

---

### 3. text_filtering.json
**文本过滤与清洗 Pipeline**

演示文本数据的深度清洗流程：
- 移除重复标点
- 特殊字符过滤
- 平均词长过滤
- 词干提取
- 精确去重
- 压缩保存

**适用场景**: 语料库清洗，NLP 数据预处理

---

### 4. multimodal_processing.json
**多模态数据处理 Pipeline**

演示同时处理文本和图像的流程：
- 加载多模态数据
- 数据验证（文本+图像）
- 文本归一化
- 图像质量过滤
- 格式对齐

**适用场景**: VLM 训练数据准备，图文对处理

---

### 5. deduplication_aggregation.json
**数据去重与聚合 Pipeline**

演示大规模数据的去重和统计分析：
- 精确去重
- 相似度去重（MinHash）
- 分组统计
- 属性聚合

**适用场景**: 大规模语料去重，数据分布分析

---

## 如何使用示例

### 方法 1: 使用命令行工具

```bash
# 加载示例配置
python -m multimodal_data_processor validate skills/examples/basic_pipeline.json

# 执行 pipeline
python -m multimodal_data_processor run skills/examples/basic_pipeline.json
```

### 方法 2: 使用 API

```python
import json
from multimodal_data_processor import validate_pipeline_config, execute_pipeline

# 加载示例配置
with open('skills/examples/basic_pipeline.json') as f:
    example = json.load(f)

# 验证配置
result = validate_pipeline_config(example['config'])
print(result)

# 执行 pipeline
result = execute_pipeline(example['config'])
print(result)
```

### 方法 3: 使用 Agent 工具

```json
{
  "name": "validate_pipeline_config",
  "arguments": {
    "config": {
      "pipeline": {
        "operations": [
          {
            "name": "text_loading",
            "params": {
              "data_paths": ["./data/token_count_sample.json"]
            }
          },
          {
            "name": "token_count_mapping",
            "params": {
              "text_field": "content",
              "tokenizer": "whitespace"
            }
          }
        ]
      }
    }
  }
}
```

## 修改示例

在使用示例前，建议根据实际需求修改以下参数：

1. **数据路径**: 修改 `data_paths` 为你的实际数据路径
2. **字段名称**: 确保字段名称与你的数据一致
3. **过滤阈值**: 根据数据特点调整过滤参数
4. **输出路径**: 修改输出路径避免覆盖现有文件

## 创建自定义 Pipeline

参考示例的结构，你可以创建自己的 Pipeline：

```json
{
  "name": "我的自定义 Pipeline",
  "description": "描述这个 Pipeline 的功能",
  "config": {
    "pipeline": {
      "operations": [
        {
          "name": "操作名称",
          "params": {
            "参数": "值"
          }
        }
      ]
    }
  }
}
```

使用 `describe_operation` 工具了解每个操作的参数详情。

## 最佳实践

1. **先验证后执行**: 始终先调用 `validate_pipeline_config` 验证配置
2. **小数据测试**: 先用小数据集测试 Pipeline 逻辑
3. **启用追踪**: 使用 `get_tracking_report` 监控数据变化
4. **保存检查点**: 长时间运行的任务启用检查点功能
5. **分阶段处理**: 复杂流程可以拆分为多个小 Pipeline

## 获取帮助

- 查看操作详情: `describe_operation(name="操作名称")`
- 列出可用操作: `list_operations(category="分类名称")`
- 获取数据信息: `get_data_stats(data_path="路径", sample_size=5)`
- 查看执行报告: `get_tracking_report(session_id="会话ID")`

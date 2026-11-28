# AscendDataForge - 多模态数据处理框架

基于 Ray Data 分布式计算框架构建的多模态数据处理框架，支持文本、图像、视频、音频等多种数据类型的清洗、过滤、筛选、增强、格式化、去重和生成。

## 快速开始

### 1. 查看可用操作

```json
{
  "name": "list_operations",
  "arguments": {}
}
```

或按分类过滤：
```json
{
  "name": "list_operations",
  "arguments": {
    "category": "filtering"
  }
}
```

### 2. 了解操作详情

```json
{
  "name": "describe_operation",
  "arguments": {
    "name": "token_count_mapping"
  }
}
```

### 3. 预览数据

```json
{
  "name": "get_data_stats",
  "arguments": {
    "data_path": "./data/sample.json",
    "sample_size": 5
  }
}
```

### 4. 构建并验证 Pipeline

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
              "data_paths": ["./data/sample.json"]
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

### 5. 执行 Pipeline

```json
{
  "name": "execute_pipeline",
  "arguments": {
    "config": {
      "pipeline": {
        "operations": [
          {
            "name": "text_loading",
            "params": {
              "data_paths": ["./data/sample.json"]
            }
          },
          {
            "name": "token_count_mapping",
            "params": {
              "text_field": "content",
              "tokenizer": "whitespace"
            }
          },
          {
            "name": "text_saving",
            "params": {
              "output_path": "./data/output",
              "format": "json"
            }
          }
        ]
      }
    }
  }
}
```

返回示例：
```json
{
  "success": true,
  "session_id": "167208aa-f944-436b-a72e-040bb0226f01",
  "summary": {
    "total_operations": 3,
    "input_records": 1000,
    "output_records": 1000,
    "total_time": "12.34s"
  }
}
```

### 6. 查看执行报告

```json
{
  "name": "get_tracking_report",
  "arguments": {
    "session_id": "167208aa-f944-436b-a72e-040bb0226f01"
  }
}
```

## 操作分类

| 分类 | 描述 | 典型操作 |
|------|------|----------|
| loading | 数据加载 | text_loading, image_loading, multi_modal_loading |
| saving | 数据保存 | text_saving, image_saving, multi_modal_saving |
| cleaning | 数据清洗 | invalid_data_removal, corrupted_data_fix |
| filtering | 数据过滤 | quality_based_filter, image_size_filter, blocklist_filter |
| augmentation | 数据增强 | text_augmentation, image_random_crop, audio_augmentation |
| formatting | 格式化 | uniform_format_conversion, schema_alignment |
| deduplication | 去重 | exact_duplicate_removal, similarity_based_dedup |
| generation | 数据生成 | synthetic_data_generation, cross_modal_generation |
| selection | 数据选择 | feature_based_selection, semantic_similarity_selection |
| aggregation | 聚合 | entity_attribute_aggregation, nested_aggregation |
| grouping | 分组 | key_value_grouping, naive_grouping |
| mapping | 映射 | token_count_mapping, text_chunk_mapping |
| common | 通用操作 | fusion_operator, special_characters_operator |

## 常用工作流

### 文本数据处理流程

```
数据加载 (text_loading)
    ↓
基础清洗 (remove_stopwords, remove_repetitions_punctuation)
    ↓
过滤 (quality_based_filter, special_char_filter)
    ↓
增强 (text_augmentation, stemming_lemmatization)
    ↓
统计分析 (token_count_mapping)
    ↓
数据保存 (text_saving)
```

### 图像数据处理流程

```
数据加载 (image_loading 或 multi_modal_loading)
    ↓
质量过滤 (image_size_filter, image_nsfw_filter)
    ↓
增强处理 (image_random_crop, image_random_flip)
    ↓
特征提取 (image_canny, image_captioning)
    ↓
数据保存 (image_saving 或 multi_modal_saving)
```

### 多模态数据处理流程

```
数据加载 (multi_modal_loading)
    ↓
模态验证 (multimodal_validation_mapping)
    ↓
分别处理各模态
    ↓
数据对齐 (schema_alignment)
    ↓
数据保存 (multi_modal_saving)
```

## 工具函数详解

### list_operations

列出所有可用操作及其摘要信息。

**参数：**
- `category` (可选): 按操作分类过滤

**返回：**
- 操作列表，包含名称、分类、描述和实现状态

### describe_operation

获取某个操作的完整参数说明、默认值和使用示例。

**参数：**
- `name` (必需): 操作的注册名称

**返回：**
- 参数说明、默认值、使用示例

### validate_pipeline_config

在执行 pipeline 之前验证配置的合法性。

**参数：**
- `config` (必需): pipeline 配置字典

**返回：**
- 验证结果，包含错误和警告列表

### execute_pipeline

执行完整的数据处理 pipeline。

**参数：**
- `config` (必需): pipeline 配置
- `session_id` (可选): 指定会话 ID

**返回：**
- 执行摘要和 session_id

### resume_pipeline

从检查点恢复中断的 pipeline 执行。

**参数：**
- `checkpoint_id` (必需): 检查点 ID

**返回：**
- 恢复执行结果

### get_tracking_report

获取某次 pipeline 执行的详细数据变化追踪报告。

**参数：**
- `session_id` (必需): 执行会话 ID

**返回：**
- 详细的追踪报告，包含每个操作前后的变化

### get_data_stats

快速获取数据文件的基本统计信息。

**参数：**
- `data_path` (必需): 数据文件路径
- `sample_size` (可选): 样本记录数，默认 5

**返回：**
- 记录数、字段名、类型、样本记录

## 配置格式

Pipeline 配置使用以下格式：

```json
{
  "pipeline": {
    "operations": [
      {
        "name": "操作名称",
        "params": {
          "参数名": "参数值"
        }
      }
    ]
  }
}
```

## 注意事项

### 1. Ray 环境

Pipeline 执行需要 Ray 环境。首次执行时会自动初始化，也可以通过环境变量配置：
```bash
export RAY_ADDRESS=auto  # 使用本地自动检测
```

### 2. 检查点

长时间运行的 pipeline 建议启用检查点功能，以便在失败时恢复：
- 检查点文件保存在 `./checkpoints/` 目录
- 使用 `resume_pipeline` 恢复执行

### 3. 资源需求

- 小型数据集 (< 10k 条): 本地模式即可
- 中型数据集 (10k-1M 条): 建议 4-8 核 CPU
- 大型数据集 (> 1M 条): 建议集群模式

### 4. 错误处理

Pipeline 执行失败时：
1. 检查 validate_pipeline_config 的错误提示
2. 查看日志输出了解详细错误
3. 修复后使用 resume_pipeline 恢复

## 示例

更多示例请查看 `examples/` 目录：
- `basic_pipeline.json` - 基础 pipeline 示例
- `image_processing.json` - 图像处理示例
- `text_filtering.json` - 文本过滤示例

## 相关资源

- 项目根目录 README.md - 项目总体介绍
- docs/DEVELOPER_GUIDE.md - 开发者指南
- docs/EXTENSION_DESIGN.md - 扩展设计文档

---
name: dataforge
description: AscendDataForge multimodal data processing framework. Use for text (JSON, JSONL, CSV, TXT), image (JPG, PNG, BMP, WEBP), audio (WAV, MP3, FLAC, OGG), video (MP4, AVI, MOV, MKV, WEBM) loading, cleaning, filtering, augmentation, formatting, deduplication, generation, and saving. Supports Ray Data based distributed pipeline execution with checkpoint/resume.
---

# AscendDataForge - Multimodal Data Processing Framework

## Introduction

AscendDataForge is a multimodal data processing framework built on the Ray Data distributed computing framework. It supports cleaning, filtering, selection, augmentation, formatting, deduplication, and generation of various data types including text, images, video, and audio.

## Core Capabilities

### Supported Data Modalities

- **Text**: JSON, JSONL, CSV, TXT
- **Image**: JPG, JPEG, PNG, BMP, WEBP
- **Audio**: WAV, MP3, FLAC, OGG
- **Video**: MP4, AVI, MOV, MKV, WEBM

### Operation Categories

| Category | Description |
|----------|-------------|
| loading | Load multimodal data from various data sources |
| saving | Save processed data to various formats |
| cleaning | Clean and fix data quality issues |
| filtering | Filter data based on rules or models |
| augmentation | Augment datasets to improve data diversity |
| formatting | Unify data formats and structures |
| deduplication | Detect and remove duplicate data |
| generation | Generate synthetic data |
| selection | Select data subsets based on specific conditions |
| aggregation | Summarize and aggregate data |
| grouping | Group data by conditions |
| mapping | Field mapping and transformation |
| common | Common auxiliary operations |

## Tool Functions

This Skill provides 7 core tool functions:

### 1. list_operations

Lists all available operations with summary information.

**Parameters:**
- `category` (optional): Filter by operation category

### 2. describe_operation

Get complete parameter description, default values, and usage examples for an operation.

**Parameters:**
- `name` (required): Registered name of the operation

### 3. validate_pipeline_config

Validates the configuration legality before executing a pipeline.

**Parameters:**
- `config` (required): Pipeline configuration dictionary

### 4. execute_pipeline

Executes a complete data processing pipeline.

**Parameters:**
- `config` (required): Pipeline configuration
- `session_id` (optional): Specify session ID

### 5. resume_pipeline

Resumes an interrupted pipeline execution from a checkpoint.

**Parameters:**
- `checkpoint_id` (required): Checkpoint ID

### 6. get_tracking_report

Gets detailed data change tracking report for a pipeline execution.

**Parameters:**
- `session_id` (required): Execution session ID

### 7. get_data_stats

Quickly get basic statistics for data files.

**Parameters:**
- `data_path` (required): Data file path
- `sample_size` (optional): Number of sample records

## Quick Start

### Basic Usage Flow

```
1. list_operations()              → View available operations
2. describe_operation(name="xxx") → Understand specific parameters
3. get_data_stats(path="...")    → Understand data structure
4. validate_pipeline_config(...) → Validate configuration
5. execute_pipeline(...)         → Execute processing
6. get_tracking_report(session_id) → View results
```

### Simple Example

```json
{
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
          "text_field": "content"
        }
      },
      {
        "name": "text_saving",
        "params": {
          "output_path": "./data/output"
        }
      }
    ]
  }
}
```

## Configuration Format

Pipeline configuration uses the following format:

```json
{
  "pipeline": {
    "operations": [
      {
        "name": "operation_name",
        "params": {
          "param_name": "param_value"
        }
      }
    ]
  }
}
```

## Runtime Requirements

- Python >= 3.8
- Ray >= 2.0.0
- NumPy, Pydantic, Pillow, etc. (see requirements.txt)

## Examples

See `examples/` directory:
- `basic_pipeline.json` - Basic text processing
- `image_processing.json` - Image processing pipeline
- `text_filtering.json` - Text cleaning and filtering
- `multimodal_processing.json` - Multimodal processing
- `deduplication_aggregation.json` - Deduplication and aggregation

## Notes

1. **Ray Environment**: Pipeline execution requires Ray environment, which will be automatically initialized on first execution
2. **Checkpoints**: It is recommended to enable checkpoint functionality for long-running pipelines
3. **Resource Requirements**: Large datasets require more computing resources
4. **Error Recovery**: Use `resume_pipeline` to recover from pipeline failures

## Version Information

- **Version**: 0.1.0
- **Author**: Multimodal Processing Framework
- **License**: Apache-2.0

## Related Links

- Project README: `../README.md`
- Developer Guide: `../docs/DEVELOPER_GUIDE.md`
- Detailed Documentation: `../docs/`

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于YAML构建流水线的示例代码

展示了如何通过YAML配置文件来定义和执行数据处理流水线，
包括文本处理、图像处理、多模态数据处理等场景。

注意：本示例只使用已实现的算子（loading, saving, filtering, deduplication）
"""

import os
import sys
import tempfile
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from multimodal_data_processor import MultimodalPipeline
from multimodal_data_processor.core.config import PipelineConfiguration
from examples.common import init_ray, shutdown_ray


def example_1_basic_yaml_pipeline():
    """示例1: 基础YAML配置流水线 - 只使用已实现的算子"""
    print("\n" + "=" * 60)
    print("示例1: 基础YAML配置流水线")
    print("=" * 60)

    yaml_content = """
global:
  logging_level: info
  temp_dir: ./temp
  cache_dir: ./cache

data:
  input_path: ./data/input/text_data.json
  output_path: ./data/output/processed_text
  modalities:
    - text

resources:
  cpu: 2
  memory: 2GB

pipeline:
  operations:
    - name: text_loading
      params:
        data_paths:
          - ./data/input/text_data.json
        modalities:
          - text

    - name: exact_duplicate_removal
      params:
        fields:
          - text
        ignore_case: true

    - name: blocklist_filter
      params:
        blocklist:
          - spam
          - advertisement
        case_sensitive: false
        match_mode: any

    - name: text_saving
      params:
        output_path: ./data/output/processed_text
        format: json
"""

    temp_yaml_path = os.path.join(tempfile.gettempdir(), "basic_pipeline_config.yaml")
    with open(temp_yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"\n已创建临时YAML配置文件")

    # 创建示例数据
    input_dir = "./data/input"
    output_dir = "./data/output/processed_text"
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    import json
    sample_data = [
        {"id": 1, "text": "This is a sample text for processing."},
        {"id": 2, "text": "Another example with some content."},
        {"id": 3, "text": "This is a sample text for processing."},
    ]
    input_file = os.path.join(input_dir, "text_data.json")
    with open(input_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    print(f"已创建示例输入数据: {input_file}")

    try:
        print("\n>>> 创建流水线...")
        pipeline = MultimodalPipeline(config=temp_yaml_path)
        print(f"流水线创建成功，包含 {len(pipeline.operations)} 个操作")
        for i, op in enumerate(pipeline.operations):
            print(f"  [{i+1}] {op.name}")

        print("\n>>> 执行流水线处理数据...")
        result = pipeline.run()
        print(f"流水线执行完成！")

        # 检查输出并整理文件
        output_files = os.listdir(output_dir) if os.path.exists(output_dir) else []
        if output_files:
            print(f"\n输出文件已生成: {output_dir}/")

            # Ray Data 保存的 JSON 文件实际是 JSONL 格式，整理文件扩展名
            for f in output_files:
                if f.endswith('.json') and not f.endswith('.jsonl'):
                    old_path = os.path.join(output_dir, f)
                    new_path = os.path.join(output_dir, f.replace('.json', '.jsonl'))
                    os.rename(old_path, new_path)
                    print(f"  - {f} -> {f.replace('.json', '.jsonl')} (重命名为JSONL格式)")

            # 重新列出文件
            output_files = os.listdir(output_dir)
            for f in sorted(output_files):
                file_path = os.path.join(output_dir, f)
                file_size = os.path.getsize(file_path) if os.path.isfile(file_path) else 0
                print(f"  - {f} ({file_size} bytes)")

            # 读取并显示内容
            for f in output_files:
                if f.endswith('.jsonl'):
                    print(f"\n{f} 文件内容:")
                    with open(os.path.join(output_dir, f), 'r', encoding='utf-8') as rf:
                        content = rf.read()
                        print(content)
                    break
        else:
            print(f"\n注意: 输出目录为空: {output_dir}")

    except Exception as e:
        print(f"执行流水线时出错: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)


def main():
    """主函数"""
    print("=" * 60)
    print("基于YAML构建流水线的示例代码")
    print("=" * 60)

    init_ray(num_cpus=2)

    try:
        example_1_basic_yaml_pipeline()
        print("\n" + "=" * 60)
        print("示例运行完成！")
        print("=" * 60)
    finally:
        shutdown_ray()


if __name__ == "__main__":
    main()

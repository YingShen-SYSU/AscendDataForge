#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于YAML构建DAG（有向无环图）流水线的示例代码

展示了如何通过YAML配置文件来定义和执行DAG形式的数据处理流水线。

注意：本示例只使用已实现的算子（loading, saving, filtering, deduplication）
"""

import os
import sys
import tempfile
import yaml
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from multimodal_data_processor import MultimodalPipeline
from multimodal_data_processor.core.pipeline import DAGPipeline
from multimodal_data_processor.core.dag.dag_models import DAGDefinition
from examples.common import init_ray, shutdown_ray


def example_1_simple_dag():
    """
    示例1: 简单的串行DAG流水线

    只使用已实现的算子，串行执行确保稳定性。
    """
    print("\n" + "=" * 60)
    print("示例1: 简单的串行DAG流水线")
    print("=" * 60)

    # 创建输入数据
    input_dir = "./data/input"
    output_dir = "./data/output/dag_simple"
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    import json
    sample_data = [
        {"id": 1, "text": "This is a sample text for processing."},
        {"id": 2, "text": "Another example with advertisement spam."},
        {"id": 3, "text": "This is a sample text for processing."},
        {"id": 4, "text": "Short"},
    ]
    input_file = os.path.join(input_dir, "simple_data.json")
    with open(input_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    print(f"已创建示例输入数据: {input_file}")

    yaml_content = """
dag:
  entry_nodes:
    - load
  exit_nodes:
    - save

  nodes:
    - id: load
      operation: text_loading
      params:
        data_paths:
          - ./data/input/simple_data.json
        modalities:
          - text

    - id: filter1
      operation: blocklist_filter
      depends_on:
        - load
      params:
        blocklist:
          - spam
          - advertisement
        case_sensitive: false
        match_mode: any

    - id: filter2
      operation: ngram_sample_filter
      depends_on:
        - filter1
      params:
        n: 3
        max_repetition_ratio: 0.3

    - id: dedup
      operation: exact_duplicate_removal
      depends_on:
        - filter2
      params:
        fields:
          - text
        ignore_case: true

    - id: save
      operation: text_saving
      depends_on:
        - dedup
      params:
        output_path: ./data/output/dag_simple
        format: json
"""

    temp_yaml_path = os.path.join(tempfile.gettempdir(), "simple_dag.yaml")
    with open(temp_yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print("\nDAG结构 (串行):")
    print("  load → filter1 → filter2 → dedup → save")
    print("\n节点说明:")
    print("  1. load: 加载文本数据")
    print("  2. filter1: 黑名单过滤")
    print("  3. filter2: N-gram重复过滤")
    print("  4. dedup: 精确去重")
    print("  5. save: 保存结果")

    try:
        # 使用串行模式 (enable_parallel=False) 确保稳定
        dag_pipeline = DAGPipeline.from_yaml(temp_yaml_path, enable_parallel=False)
        print(f"\nDAG流水线创建成功")
        print(f"可视化结构:\n{dag_pipeline.visualize()}")

        print("\n>>> 执行DAG流水线 (串行模式)...")
        start_time = time.time()
        results = dag_pipeline.run()
        elapsed = time.time() - start_time
        print(f"DAG流水线执行完成！耗时: {elapsed:.2f}s")

        # 检查输出
        output_files = os.listdir(output_dir) if os.path.exists(output_dir) else []
        if output_files:
            print(f"\n输出文件已生成: {output_dir}/")

            # 整理文件扩展名
            for f in output_files:
                if f.endswith('.json') and not f.endswith('.jsonl'):
                    os.rename(os.path.join(output_dir, f),
                             os.path.join(output_dir, f.replace('.json', '.jsonl')))

            output_files = os.listdir(output_dir)
            for f in sorted(output_files):
                file_path = os.path.join(output_dir, f)
                file_size = os.path.getsize(file_path)
                print(f"  - {f} ({file_size} bytes)")

            # 显示内容
            for f in output_files:
                if f.endswith('.jsonl'):
                    print(f"\n{f} 文件内容:")
                    with open(os.path.join(output_dir, f), 'r', encoding='utf-8') as rf:
                        print(rf.read())
                    break
        else:
            print(f"\n注意: 输出目录为空")

    except Exception as e:
        print(f"执行DAG流水线时出错: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)


def example_2_multimodal_dag():
    """
    示例2: 多模态DAG流水线

    展示如何并行处理文本和图像数据。
    """
    print("\n" + "=" * 60)
    print("示例2: 多模态DAG流水线")
    print("=" * 60)

    # 创建输入数据
    input_dir = "./data/input"
    os.makedirs(input_dir, exist_ok=True)

    import json
    sample_data = [
        {"id": 1, "text": "Sample text for multimodal processing.", "image_path": "./data/images/1.jpg"},
        {"id": 2, "text": "Another text sample.", "image_path": "./data/images/2.jpg"},
    ]
    input_file = os.path.join(input_dir, "multimodal_data.json")
    with open(input_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    print(f"已创建示例输入数据: {input_file}")

    yaml_content = """
dag:
  entry_nodes:
    - load
  exit_nodes:
    - save

  nodes:
    - id: load
      operation: multimodal_loading
      params:
        data_paths:
          - ./data/input/multimodal_data.json
        modalities:
          - text
          - image

    - id: filter_text
      operation: blocklist_filter
      depends_on:
        - load
      params:
        blocklist: []
        case_sensitive: false

    - id: filter_image
      operation: image_size_filter
      depends_on:
        - load
      params:
        min_width: 100
        min_height: 100

    - id: dedup_text
      operation: exact_duplicate_removal
      depends_on:
        - filter_text
      params:
        fields:
          - text
        ignore_case: true

    - id: save
      operation: multimodal_saving
      depends_on:
        - dedup_text
        - filter_image
      params:
        output_path: ./data/output/multimodal_dag
        format: parquet
"""

    temp_yaml_path = os.path.join(tempfile.gettempdir(), "multimodal_dag.yaml")
    with open(temp_yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print("\nDAG结构:")
    print("  load")
    print("   ↓")
    print("  [filter_text ∥ filter_image] (并行分支)")
    print("   ↓")
    print("  dedup_text → save (合并保存)")

    try:
        # 使用串行模式
        dag_pipeline = DAGPipeline.from_yaml(temp_yaml_path, enable_parallel=False)
        print(f"\nDAG流水线创建成功")
        print(f"可视化结构:\n{dag_pipeline.visualize()}")

        print("\n>>> 执行DAG流水线...")
        start_time = time.time()
        results = dag_pipeline.run()
        elapsed = time.time() - start_time
        print(f"DAG流水线执行完成！耗时: {elapsed:.2f}s")

        for node_id, ds in results.items():
            print(f"  出口节点 {node_id}: {type(ds).__name__}")

    except Exception as e:
        print(f"执行DAG流水线时出错: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if os.path.exists(temp_yaml_path):
            os.remove(temp_yaml_path)


def main():
    """主函数"""
    print("=" * 60)
    print("基于YAML构建DAG流水线的示例代码")
    print("=" * 60)
    print("\n只使用已实现的算子，会实际执行并生成输出文件")

    init_ray(num_cpus=2)

    try:
        example_1_simple_dag()
        example_2_multimodal_dag()

        print("\n" + "=" * 60)
        print("所有示例运行完成！")
        print("=" * 60)

        # 显示生成的输出文件
        print("\n生成的输出文件:")
        for root, dirs, files in os.walk("./data/output"):
            for f in files:
                if f.endswith('.jsonl'):
                    path = os.path.join(root, f)
                    size = os.path.getsize(path)
                    print(f"  {path} ({size} bytes)")

    finally:
        shutdown_ray()


if __name__ == "__main__":
    main()

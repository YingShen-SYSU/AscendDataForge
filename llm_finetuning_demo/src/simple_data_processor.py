#!/usr/bin/env python3
"""
简化版数据处理器 - 不依赖AscendDataForge pipeline
直接处理JSONL数据
"""

import json
import os
from pathlib import Path
from collections import Counter

def process_data():
    """处理训练数据"""
    input_path = Path("data/sample_train.jsonl")
    output_path = Path("data/processed/train_processed.jsonl")
    
    print("=" * 60)
    print("🔄 数据处理流程")
    print("=" * 60)
    
    # 创建输出目录
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 读取数据
    print(f"\n📄 加载数据: {input_path}")
    records = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    
    print(f"✅ 加载了 {len(records)} 条记录")
    
    # 1. 去重（基于messages内容）
    print("\n🔍 Step 1: 去重")
    seen = set()
    unique_records = []
    for record in records:
        # 使用messages作为去重key
        key = json.dumps(record.get('messages', []), sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique_records.append(record)
    
    removed = len(records) - len(unique_records)
    print(f"   原始记录: {len(records)}")
    print(f"   去重后: {len(unique_records)}")
    print(f"   删除重复: {removed}")
    
    # 2. Token计数
    print("\n🔍 Step 2: Token计数")
    for record in unique_records:
        messages = record.get('messages', [])
        # 简单计算：将所有文本分词
        all_text = ' '.join([m.get('content', '') for m in messages])
        # 使用空格分词
        tokens = all_text.split()
        record['token_count'] = len(tokens)
    
    # 统计
    token_counts = [r['token_count'] for r in unique_records]
    print(f"   Token统计:")
    print(f"     最小: {min(token_counts)}")
    print(f"     最大: {max(token_counts)}")
    print(f"     平均: {sum(token_counts)/len(token_counts):.1f}")
    
    # 3. 过滤（保留token数在10-500之间的）
    print("\n🔍 Step 3: Token数过滤 (10-500)")
    filtered_records = [
        r for r in unique_records 
        if 10 <= r['token_count'] <= 500
    ]
    
    removed = len(unique_records) - len(filtered_records)
    print(f"   过滤前: {len(unique_records)}")
    print(f"   过滤后: {len(filtered_records)}")
    print(f"   删除: {removed}")
    
    # 4. 保存处理后的数据
    print(f"\n💾 保存处理后的数据: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in filtered_records:
            # 移除token_count字段，保持原始格式
            record_clean = {k: v for k, v in record.items() if k != 'token_count'}
            f.write(json.dumps(record_clean, ensure_ascii=False) + '\n')
    
    print(f"✅ 数据处理完成！")
    print(f"   输出文件: {output_path}")
    print(f"   最终记录数: {len(filtered_records)}")
    
    return str(output_path)

if __name__ == "__main__":
    process_data()

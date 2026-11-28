"""
创建一个示例自定义算子模块，展示如何在不修改核心代码的情况下添加新算子
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from multimodal_data_processor.core.pipeline import register_operation
from multimodal_data_processor.core.operation import Operation
from typing import Any, Dict, Optional
import ray


@register_operation('custom_word_count')
class WordCountOperation(Operation):
    """单词计数操作，统计文本字段中的单词数量"""
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self.text_field = self.params.get('text_field', 'text')
        self.count_field = self.params.get('count_field', 'word_count')
    
    def execute(self, dataset: ray.data.Dataset):
        """
        统计每条记录中文本字段的单词数量

        Args:
            dataset: 输入数据集

        Returns:
            添加了单词计数字段的数据集
        """
        def count_words(row):
            row = row.copy()  # 避免修改原始数据
            if self.text_field in row and isinstance(row[self.text_field], str):
                row[self.count_field] = len(row[self.text_field].split())
            else:
                row[self.count_field] = 0
            return row
            
        return dataset.map(count_words)


@register_operation('custom_prefix_adder')
class PrefixAdderOperation(Operation):
    """前缀添加操作，给文本字段添加指定前缀"""
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self.text_field = self.params.get('text_field', 'text')
        self.prefix = self.params.get('prefix', '[PREFIX] ')
    
    def execute(self, dataset: ray.data.Dataset):
        """
        给指定字段的文本添加前缀

        Args:
            dataset: 输入数据集

        Returns:
            添加了前缀的数据集
        """
        def add_prefix(row):
            row = row.copy()  # 避免修改原始数据
            if self.text_field in row and isinstance(row[self.text_field], str):
                row[self.text_field] = self.prefix + row[self.text_field]
            return row
            
        return dataset.map(add_prefix)
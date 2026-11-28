from typing import Any, Dict, Optional
import ray
from .deduplication_operator import DeduplicationOperation
from ...core.dataset import MultimodalDataset


class ExactDuplicateRemovalOperation(DeduplicationOperation):
    """精确重复移除操作"""


    PARAMS_SCHEMA = {
        "category":    "deduplication",
        "description": "精确去重，移除完全相同的数据记录（调用 Ray Dataset.distinct()）",
        "params":      {},
        "example":     {},
    }

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.deduplicate(dataset)

    def deduplicate(self, dataset):
        """
        实现精确重复数据移除的逻辑
        
        使用 Ray Dataset 的 groupby + 聚合来去重
        """
        import json
        
        # 方法: 使用 map_batches 进行去重
        # Ray 2.5+ 要求返回 dict 而不是 list
        def deduplicate_batch(batch):
            """对 batch 进行去重，返回 dict 格式"""
            seen = set()
            unique_rows = []
            
            # batch 是 dict 格式，key 是列名，value 是 list
            # 需要转换为行列表
            if isinstance(batch, dict):
                # 获取 batch 大小
                batch_size = len(list(batch.values())[0]) if batch else 0
                rows = []
                for i in range(batch_size):
                    row = {k: v[i] for k, v in batch.items()}
                    rows.append(row)
            else:
                rows = batch
            
            # 去重
            for row in rows:
                row_key = json.dumps(row, sort_keys=True, default=str)
                if row_key not in seen:
                    seen.add(row_key)
                    unique_rows.append(row)
            
            # 转换回 dict 格式
            if unique_rows:
                result = {k: [row[k] for row in unique_rows] for k in unique_rows[0].keys()}
            else:
                result = {}
            
            return result
        
        # 使用 map_batches 进行去重
        return dataset.map_batches(deduplicate_batch, batch_size=1000)

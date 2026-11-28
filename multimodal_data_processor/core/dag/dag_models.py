from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel


class EdgeType(str, Enum):
    DATA_FLOW = "data_flow"      # 标准数据流
    CONDITIONAL = "conditional"  # 条件路由
    MERGE = "merge"              # 数据合并
    BROADCAST = "broadcast"      # 广播（一份数据流向多个节点）


@dataclass
class DAGNode:
    node_id: str
    operation_name: str               # OperationRegistry 中的注册名
    params: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)  # 前置节点 ID 列表
    condition: Optional[str] = None   # Python 表达式；False 则透传输入
    merge_strategy: str = "union"     # 多输入合并策略：union / zip


@dataclass
class DAGEdge:
    source_node_id: str
    target_node_id: str
    edge_type: EdgeType = EdgeType.DATA_FLOW
    condition_expr: Optional[str] = None


class DAGDefinition(BaseModel):
    """DAG 定义模型，支持从 YAML 加载。"""

    nodes: List[Dict[str, Any]]
    entry_nodes: List[str]    # 无前置依赖的入口节点 ID
    exit_nodes: List[str]     # 无后继依赖的出口节点 ID

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "DAGDefinition":
        """从 YAML 文件加载 DAG 定义。

        YAML 格式示例（与 pipeline_example.yaml 同级）：
            dag:
              entry_nodes: [load_text]
              exit_nodes: [save_merged]
              nodes:
                - id: load_text
                  operation: text_loading
                  params: {}
        """
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        dag_data = data.get("dag", data)
        return cls(
            nodes=dag_data.get("nodes", []),
            entry_nodes=dag_data.get("entry_nodes", []),
            exit_nodes=dag_data.get("exit_nodes", []),
        )

    def to_dag_nodes(self) -> Dict[str, DAGNode]:
        """将 nodes 列表转换为 {node_id: DAGNode} 字典。"""
        result: Dict[str, DAGNode] = {}
        for n in self.nodes:
            node_id = n.get("id") or n.get("node_id")
            if not node_id:
                continue
            result[node_id] = DAGNode(
                node_id=node_id,
                operation_name=n.get("operation") or n.get("operation_name", ""),
                params=n.get("params", {}),
                depends_on=n.get("depends_on", []),
                condition=n.get("condition"),
                merge_strategy=n.get("merge_strategy", "union"),
            )
        return result

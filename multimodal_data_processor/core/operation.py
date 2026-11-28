from typing import Any, Dict, Optional
from abc import ABC, abstractmethod

from .dataset import MultimodalDataset
from ..tracking.tracking import OperationType


class Operation(ABC):
    """操作基类，所有数据处理操作的父类。

    子类约定：
      - 设置类变量 operation_type（OperationType 枚举值）
      - 可选地声明 PARAMS_SCHEMA 以描述参数规格，格式：
          {
              "params": {
                  "field_name": {
                      "type": "str",
                      "required": True/False,
                      "default": <value>,   # 仅在 required=False 时有效
                      "description": "...",
                  },
                  ...
              }
          }
        __init__ 会自动根据 PARAMS_SCHEMA 填充默认值并验证必填参数。
      - 可选地声明 RESOURCE_HINT（OperationResourceHint）覆盖自适应调度的默认推荐。
    """

    # 子类必须设置
    operation_type: OperationType = None

    # 子类可选地声明参数规格，供自动验证和文档生成使用
    PARAMS_SCHEMA: Dict[str, Any] = {}

    # 子类可选地声明资源提示，供自适应资源调度器使用（优先级最高）
    RESOURCE_HINT: Optional[Any] = None  # OperationResourceHint

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        if self.operation_type is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} must set class variable 'operation_type'. "
                f"Example: operation_type = OperationType.CLEANING"
            )
        self.params = self._apply_param_defaults(params or {})
        self.name = self.__class__.__name__

    @classmethod
    def _apply_param_defaults(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        """根据 PARAMS_SCHEMA 验证必填参数并填充缺省值。

        - required=True 且未提供 → 抛 ValueError
        - 未提供且 schema 中有 default → 自动填充
        - PARAMS_SCHEMA 为空或无 'params' 键 → 原样返回
        """
        schema_params = cls.PARAMS_SCHEMA.get("params", {})
        if not schema_params:
            return dict(params)

        result = dict(params)
        for key, spec in schema_params.items():
            if key in result:
                continue
            if spec.get("required", False):
                raise ValueError(
                    f"{cls.__name__}: missing required parameter '{key}'. "
                    f"{spec.get('description', '')}"
                )
            if "default" in spec:
                result[key] = spec["default"]
        return result

    @abstractmethod
    def execute(self, dataset: Optional[MultimodalDataset]) -> MultimodalDataset:
        """执行操作，返回处理后的 MultimodalDataset。

        Args:
            dataset: 输入数据集；LoadingOperation 可接收 None。
        """

    def get_params(self) -> Dict[str, Any]:
        """返回参数字典的副本。"""
        return self.params.copy()

    def set_params(self, params: Dict[str, Any]) -> None:
        """合并更新操作参数。"""
        self.params.update(params)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(params={self.params})"

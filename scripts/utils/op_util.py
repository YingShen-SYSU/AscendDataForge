from abc import ABC, abstractmethod
import torch
from datasets import Dataset
from ...multimodal_data_processor.core.operation import Operation
from ...multimodal_data_processor.tracking.tracking import OperationType


class Operator_Base(Operation, ABC):

    def __init__(self, operator_name, accelerator="cpu", *args, **kwargs):
        params = {
            "operator_name": operator_name,
            "accelerator": accelerator,
            **kwargs
        }
        super().__init__(params=params)

        self.operator_name = operator_name
        self.accelerator = accelerator

        self.text_key = "text"
        self.image_key = "image_path"
        self.video_key = "video_path"


    def use_npu(self):
        return self.accelerator == "npu" and self._check_npu_available()

    def _check_npu_available(self) -> bool:
        """检查NPU是否可用（华为Ascend）"""
        try:
            import torch_npu
            return torch_npu.npu.is_available()
        except ImportError:
            return False

    @abstractmethod
    def process(self, instance):
        """
        Specific code for executing the operator should be written here.
        """
        pass


    def run(self, dataset):
        """
        Call operator to modify the dataset.
        """
        pass

    def execute(self, dataset):
        """
        Execute operation, return processed dataset.
        """
        return self.run(dataset)


class Modifier(Operator_Base):
    operation_type = OperationType.MAPPING

    def __init__(self, operator_name, accelerator="cpu", *args, **kwargs):
        super().__init__(operator_name, accelerator, *args, **kwargs)
        self.output_folder = "./output/"

    @abstractmethod
    def process(self, instance):
        """
        Specific code for executing the operator should be written here.
        """
        pass

    def run(self, dataset):
        return dataset.map(self.process)


class Filter(Operator_Base):
    operation_type = OperationType.FILTERING

    def __init__(self, operator_name, accelerator="cpu", *args, **kwargs):
        super().__init__(operator_name, accelerator, *args, **kwargs)

    @abstractmethod
    def process(self, instance):
        """
        Specific code for executing the operator should be written here.
        """
        pass

    def run(self, dataset):
        return dataset.filter(self.process)
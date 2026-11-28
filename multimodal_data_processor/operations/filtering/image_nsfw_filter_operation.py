import os
from typing import Any, Dict, Optional
from .filtering_operator import FilteringOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


class ImageNsfwFilterOperation(FilteringOperation):
    """图像NSFW内容过滤器

    使用预训练模型检测并过滤NSFW（不适宜工作场所）图像内容。
    基于Hugging Face的nsfw_image_detection模型，可以设置置信度阈值。

    注意：此操作需要安装transformers和torch库。
    """

    operation_type = OperationType.FILTERING

    PARAMS_SCHEMA = {
        "category": "filtering",
        "description": "使用AI模型过滤NSFW图像内容",
        "params": {
            "image_key": {
                "type": "string",
                "required": False,
                "default": "image",
                "description": "图像字段名"
            },
            "model_path": {
                "type": "string",
                "required": False,
                "default": "Falconsai/nsfw_image_detection",
                "description": "Hugging Face模型路径"
            },
            "threshold": {
                "type": "number",
                "required": False,
                "default": 0.5,
                "description": "NSFW检测阈值，超过则过滤"
            },
            "device_preference": {
                "type": "string",
                "required": False,
                "default": "auto",
                "description": "设备选择：auto(自动选择NPU>CUDA>CPU)、npu、npu:0、cuda、cuda:0、cpu等，支持指定卡号"
            }
        },
        "example": {
            "image_key": "image",
            "threshold": 0.5
        }
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self._model = None
        self._processor = None
        self._device = None

    def _get_available_device(self) -> str:
        """获取可用的计算设备，优先级：NPU > CUDA > CPU

        支持带卡号的格式，如 npu:0、cuda:1 等
        """
        preference = self.params.get('device_preference', 'auto')
        if preference.startswith('npu'):
            try:
                import torch_npu
                if torch_npu.npu.is_available():
                    return preference
            except ImportError:
                pass
            raise RuntimeError(f"NPU device requested but not available: {preference}")
        elif preference.startswith('cuda'):
            import torch
            if torch.cuda.is_available():
                return preference
            raise RuntimeError(f"CUDA device requested but not available: {preference}")
        elif preference == 'cpu':
            return 'cpu'
        # auto
        try:
            import torch_npu
            if torch_npu.npu.is_available():
                return 'npu'
        except ImportError:
            pass
        import torch
        if torch.cuda.is_available():
            return 'cuda'
        return 'cpu'

    def _load_model(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForImageClassification, AutoProcessor
                model_path = self.params.get('model_path', 'Falconsai/nsfw_image_detection')
                self._device = self._get_available_device()
                self._model = AutoModelForImageClassification.from_pretrained(model_path)
                self._model = self._model.to(self._device)
                self._model.eval()
                self._processor = AutoProcessor.from_pretrained(model_path)
            except ImportError:
                raise ImportError("transformers library is required for ImageNsfwFilterOperation. "
                                "Install it with: pip install transformers")

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        return self.filter(dataset)

    def filter(self, dataset):
        image_key = self.params.get('image_key', 'image')
        threshold = self.params.get('threshold', 0.5)

        def nsfw_filter(row):
            image_data = row.get(image_key)
            if image_data is None:
                return False

            try:
                from PIL import Image
                import torch
                import torch.nn.functional as F

                self._load_model()

                # 判断是路径字符串还是已经加载的图像数据（ndarray）
                if isinstance(image_data, str):
                    # 路径字符串：从文件读取
                    if not os.path.exists(image_data):
                        return False
                    image = Image.open(image_data)
                else:
                    # 已经是 ndarray：转换为 PIL Image
                    import numpy as np
                    image = Image.fromarray(image_data)

                with torch.no_grad():
                    inputs = self._processor(images=image, return_tensors="pt")
                    inputs = {k: v.to(self._model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
                    outputs = self._model(**inputs)
                    logits = outputs.logits[0]
                    probs = F.softmax(logits, dim=0)

                # probs[1] is NSFW probability
                return probs[1] < threshold

            except Exception:
                return False

        return dataset.filter(nsfw_filter)

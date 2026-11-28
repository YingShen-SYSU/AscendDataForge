import torch
import torch.nn.functional as F
from PIL import Image

from utils import register_model, load_model, Filter


class Image_Nsfw_Filter(Filter):
    def __init__(
        self,
        model_path="Falconsai/nsfw_image_detection",
        threshold=0.5,
        operator_name="image_nsfw_filter",
        accelerator="cpu",
        image_key="image_path",
        *args,
        **kwargs,
    ):

        super(Filter, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.operator_name = operator_name
        self.threshold = threshold

        self.image_key = image_key

        self.model_path = model_path
        self.register_model = register_model("huggingface", model_path=model_path, if_return_processor=True)

    
    def process(self, instance):

        model, _, processor, _ = load_model(self.register_model, accelerator="cpu")
        device = "cpu"

        image = Image.open(instance[self.image_key])

        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt").to(device)
            outputs = model(**inputs)
            logits = outputs.logits[0]
            probs = F.softmax(logits, dim=0)


        if probs[1] < self.threshold:
            return True
        else:
            return False



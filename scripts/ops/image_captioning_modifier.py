import torch
from PIL import Image

from utils import register_model, load_model, Modifier


class Image_Captioning_Mapper(Modifier):

    def __init__(
        self,
        model_path="Salesforce/blip-image-captioning-base",
        operator_name="image_captioning_modifier",
        accelerator="cpu",
        image_key="image_path",
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.image_key = image_key

        self.model_path = model_path
        self.register_model = register_model("huggingface", model_path=model_path, if_return_processor=True)

    def process(self, instance):

        model, _, processor, _ = load_model(self.register_model, accelerator="cpu")
        device = "cpu"

        raw_image = Image.open(instance[self.image_key])

        with torch.no_grad():
            text = "a photography of"
            inputs = processor(raw_image, text, return_tensors="pt").to(device, torch.float16)
            out = model.generate(**inputs)
            caption = processor.decode(out[0], skip_special_tokens=True)

        instance["caption"] = caption

        return instance
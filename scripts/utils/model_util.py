import torch
from functools import partial


def register_huggingface_model(model_path, device, if_return_processor=False, if_return_tokenizer=False, **model_params):

    import transformers

    config = transformers.AutoConfig.from_pretrained(model_path, **model_params)
    class_name = config.architectures[0]
    model_class = getattr(transformers, class_name)
    model = model_class.from_pretrained(model_path, **model_params).to(device)

    if if_return_processor:
        processor = transformers.AutoProcessor.from_pretrained(model_path, **model_params)
    else:
        processor = None

    if if_return_tokenizer:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, **model_params)
    else:
        tokenizer = None


    return model, config, processor, tokenizer


Model_List = {
    "huggingface": register_huggingface_model,
}


def register_model(model_name, **model_params):

    if model_name in Model_List:
        registered_model = partial(Model_List[model_name], **model_params)
    else:
        raise ValueError("Model not supported!")

    return registered_model


Loaded_Models = {}

def load_model(registered_model=None, device_id=None, accelerator="cpu"):
    global Loaded_Models

    if accelerator == "npu":
        try:
            import torch_npu
            device = "npu"
            device_id = 0 if device_id is None else device_id
        except ImportError:
            device = "cpu"
            device_id = -1
    else:
        device = "cpu"
        device_id = -1

    if device_id not in Loaded_Models:
        Loaded_Models[device_id] = {}

    if registered_model not in Loaded_Models[device_id]:
        Loaded_Models[device_id][registered_model] = registered_model(device=device)

    return Loaded_Models[device_id][registered_model]
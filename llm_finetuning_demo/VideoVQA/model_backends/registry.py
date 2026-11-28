from importlib import import_module

from .adapter import BackendAdapter


BACKENDS = {
    "llava_qwen": "model_backends.llava_qwen",
    "minicpm_v2_6": "model_backends.minicpm_v2_6",
    "qwen2_5_vl": "model_backends.qwen2_5_vl",
    "qwen2_5_vl_32b": "model_backends.qwen2_5_vl_32b",
}


def get_backend(name):
    module_name = BACKENDS.get(name)
    if module_name is None:
        supported = ", ".join(sorted(BACKENDS))
        raise ValueError(
            f"unsupported model.backend: {name}; implemented backends: {supported}"
        )
    return BackendAdapter.from_module(name, import_module(module_name))

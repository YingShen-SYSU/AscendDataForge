"""
NPU 算子适配端到端测试脚本

测试以下已适配 NPU 的算子：
1. _resolve_torch_device() — 公共设备解析函数
2. ImageNsfwFilterOperation — NSFW 图像过滤
3. VideoTextEvidenceOperation (OCR) — 视频文字识别
4. ImageCaptioningOperation — 图像描述生成
5. VideoMultigranularityDescriptionOperation — 多粒度描述
6. VideoTemporalStructureOperation (EVENT_CHAIN) — 事件链生成
7. load_action_scene_pipeline — 动作场景分类
"""
import sys
import os
import argparse
import traceback

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)

# 模型目录，通过 --model_dir 参数传入
MODEL_DIR = ""


def _mp(name):
    """返回本地模型路径"""
    return os.path.join(MODEL_DIR, name)


def test_resolve_torch_device():
    """测试 _resolve_torch_device 返回 npu"""
    print("=" * 60)
    print("[TEST 1] _resolve_torch_device()")
    print("=" * 60)
    from multimodal_data_processor.utils.video_ops_utils import _resolve_torch_device

    device = _resolve_torch_device()
    print(f"  自动检测设备: {device}")
    assert device == "npu", f"Expected 'npu', got '{device}'"

    device_explicit = _resolve_torch_device("cpu")
    print(f"  显式指定 cpu: {device_explicit}")
    assert device_explicit == "cpu"

    print("  [PASS]\n")


def test_nsfw_filter_npu():
    """测试 NSFW 过滤器在 NPU 上运行"""
    print("=" * 60)
    print("[TEST 2] ImageNsfwFilterOperation on NPU")
    print("=" * 60)

    import torch
    import torch_npu
    import numpy as np
    from PIL import Image
    import torch.nn.functional as F

    from multimodal_data_processor.operations.filtering.image_nsfw_filter_operation import ImageNsfwFilterOperation

    op = ImageNsfwFilterOperation(params={
        "device_preference": "npu:0",
        "threshold": 0.5,
        "model_path": _mp("nsfw_image_detection"),
    })
    device = op._get_available_device()
    print(f"  设备选择: {device}")
    assert device == "npu:0"

    op._load_model()
    model_device = op._model.device
    print(f"  模型设备: {model_device}")
    assert "npu" in str(model_device), f"Model not on NPU: {model_device}"

    test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    with torch.no_grad():
        inputs = op._processor(images=test_image, return_tensors="pt")
        inputs = {k: v.to(op._model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        outputs = op._model(**inputs)
        probs = F.softmax(outputs.logits[0], dim=0)
    print(f"  NSFW 概率: {probs[1].item():.4f}")
    print("  [PASS]\n")


def test_ocr_npu():
    """测试 OCR 模型在 NPU 上运行"""
    print("=" * 60)
    print("[TEST 3] VideoTextEvidenceOperation (OCR) on NPU")
    print("=" * 60)

    import torch
    import torch_npu
    from PIL import Image, ImageDraw

    from multimodal_data_processor.operations.augmentation.video_text_evidence_operation import VideoTextEvidenceOperation

    op = VideoTextEvidenceOperation(params={
        "text_evidence_mode": "OCR",
        "model_name": "trocr_small_printed",
        "device_preference": "npu:0",
    })
    # 覆盖模型路径为本地目录
    op.model_path = _mp("trocr-small-printed")
    device = op._get_available_device()
    print(f"  设备选择: {device}")
    assert device == "npu:0"

    model, processor = op._load_ocr_components()
    model_device = model.device
    print(f"  模型设备: {model_device}")
    assert "npu" in str(model_device), f"Model not on NPU: {model_device}"

    img = Image.new('RGB', (384, 64), color='white')
    draw = ImageDraw.Draw(img)
    draw.text((10, 20), "Hello World", fill='black')

    with torch.no_grad():
        pixel_values = processor(images=img, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(model.device)
        generated_ids = model.generate(pixel_values)
        result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    print(f"  OCR 识别结果: '{result}'")
    print("  [PASS]\n")


def test_image_captioning_npu():
    """测试图像描述生成在 NPU 上运行"""
    print("=" * 60)
    print("[TEST 4] ImageCaptioningOperation on NPU")
    print("=" * 60)

    import torch
    import torch_npu
    import numpy as np
    from PIL import Image

    from multimodal_data_processor.operations.augmentation.image_captioning_operation import ImageCaptioningOperation

    op = ImageCaptioningOperation(params={
        "device_preference": "npu:0",
        "model_path": _mp("blip-image-captioning-base"),
        "max_new_tokens": 16,
    })
    device = op._get_available_device()
    print(f"  设备选择: {device}")
    assert device == "npu:0"

    op._load_model()
    model_device = op._model.device
    print(f"  模型设备: {model_device}")
    assert "npu" in str(model_device), f"Model not on NPU: {model_device}"

    test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    caption = op._caption_image(test_image, "a photography of")
    print(f"  生成描述: '{caption}'")
    print("  [PASS]\n")


def test_multigranularity_description_npu():
    """测试多粒度描述在 NPU 上运行"""
    print("=" * 60)
    print("[TEST 5] VideoMultigranularityDescriptionOperation on NPU")
    print("=" * 60)

    import torch
    import torch_npu
    import numpy as np
    from PIL import Image
    import tempfile

    from multimodal_data_processor.operations.augmentation.video_multigranularity_description_operation import (
        VideoMultigranularityDescriptionOperation,
    )

    op = VideoMultigranularityDescriptionOperation(params={
        "model_name": "blip_base",
        "model_path": _mp("blip-image-captioning-base"),
        "device_preference": "npu:0",
        "max_new_tokens": 16,
    })
    device = op._get_available_device()
    print(f"  设备选择: {device}")
    assert device == "npu:0"

    model, processor, torch_mod = op._load_caption_components()
    model_device = model.device
    print(f"  模型设备: {model_device}")
    assert "npu" in str(model_device), f"Model not on NPU: {model_device}"

    test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        test_image.save(f.name)
        caption = op._caption_frame(f.name, "a picture of", model, processor, torch_mod, {})
        os.unlink(f.name)

    print(f"  生成描述: '{caption}'")
    print("  [PASS]\n")


def test_temporal_structure_npu():
    """测试时间结构 (EVENT_CHAIN) 在 NPU 上运行"""
    print("=" * 60)
    print("[TEST 6] VideoTemporalStructureOperation (EVENT_CHAIN) on NPU")
    print("=" * 60)

    import torch
    import torch_npu

    from multimodal_data_processor.operations.augmentation.video_temporal_structure_operation import (
        VideoTemporalStructureOperation,
    )

    op = VideoTemporalStructureOperation(params={
        "temporal_mode": "EVENT_CHAIN",
        "model_path": _mp("Qwen2.5-0.5B-Instruct"),
        "device_preference": "npu:0",
        "max_new_tokens": 32,
    })
    device = op._get_available_device()
    print(f"  设备选择: {device}")
    assert device == "npu:0"

    model, tokenizer = op._load_chain_components()
    model_device = model.device
    print(f"  模型设备: {model_device}")
    assert "npu" in str(model_device), f"Model not on NPU: {model_device}"

    prompt = "Summarize: A person walks into a room and sits down."
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=32, pad_token_id=tokenizer.pad_token_id)
    result = tokenizer.batch_decode(
        output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
    )[0].strip()
    print(f"  生成结果: '{result}'")
    print("  [PASS]\n")


def test_action_scene_pipeline_npu():
    """测试动作场景分类 pipeline 在 NPU 上运行"""
    print("=" * 60)
    print("[TEST 7] load_action_scene_pipeline on NPU")
    print("=" * 60)

    import torch
    import torch_npu
    import numpy as np
    from PIL import Image
    import tempfile

    from multimodal_data_processor.utils.video_ops_utils import load_action_scene_pipeline

    model_path = _mp("Human-Action-Recognition-VIT-Base-patch16-224")
    classifier = load_action_scene_pipeline(model_path, None)
    print(f"  Pipeline 设备: {classifier.device}")

    test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        test_image.save(f.name)
        predictions = classifier(f.name, top_k=1)
        os.unlink(f.name)

    print(f"  预测结果: {predictions}")
    print("  [PASS]\n")


def test_video_partition_device_npu():
    """测试 VideoPartitionOperation 的设备解析 + 模型加载到 NPU"""
    print("=" * 60)
    print("[TEST 8] VideoPartitionOperation (SEMANTIC) on NPU")
    print("=" * 60)

    from multimodal_data_processor.operations.augmentation.video_partition_operation import VideoPartitionOperation
    from multimodal_data_processor.utils.video_ops_utils import _load_semantic_encoder

    op = VideoPartitionOperation(params={
        "partition_mode": "SEMANTIC",
        "device_preference": "npu:0",
        "semantic_window_sec": 4.0,
    })
    device = op._resolve_device()
    print(f"  设备解析: {device}")
    assert device == "npu:0", f"Expected 'npu:0', got '{device}'"

    # 测试模型加载到 NPU
    print("  加载 Cosmos-Embed1 模型...")
    processor, model, torch_mod = _load_semantic_encoder("nvidia/Cosmos-Embed1-224p", device)
    model_device = model.device
    print(f"  模型设备: {model_device}")
    assert "npu" in str(model_device), f"Model not on NPU: {model_device}"
    print("  [PASS]\n")


def test_scaffold_construction_device_npu():
    """测试 VideoScaffoldConstructionOperation 的设备解析"""
    print("=" * 60)
    print("[TEST 9] VideoScaffoldConstructionOperation device resolution")
    print("=" * 60)

    from multimodal_data_processor.operations.augmentation.video_scaffold_construction_operation import (
        VideoScaffoldConstructionOperation,
    )
    from multimodal_data_processor.utils.video_ops_utils import _resolve_torch_device

    # 测试默认 None (自动检测)
    op_auto = VideoScaffoldConstructionOperation(params={
        "scaffold_mode": "ACTION_GRAPH",
        "action_scene_model_path": _mp("Human-Action-Recognition-VIT-Base-patch16-224"),
    })
    resolved = _resolve_torch_device(op_auto.action_scene_device)
    print(f"  默认设备解析 (None): {resolved}")
    assert resolved == "npu", f"Expected 'npu', got '{resolved}'"

    # 测试显式指定 npu:0
    op_npu = VideoScaffoldConstructionOperation(params={
        "scaffold_mode": "ACTION_GRAPH",
        "action_scene_device": "npu:0",
        "action_scene_model_path": _mp("Human-Action-Recognition-VIT-Base-patch16-224"),
    })
    print(f"  显式指定设备: {op_npu.action_scene_device}")
    assert op_npu.action_scene_device == "npu:0"
    print("  [PASS]\n")


def main():
    global MODEL_DIR

    parser = argparse.ArgumentParser(description="NPU 算子适配端到端测试")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="本地模型目录（必填）")
    parser.add_argument("--test", type=int, nargs="*", default=None,
                        help="只运行指定编号的测试 (例如 --test 1 2 3)")
    args = parser.parse_args()

    MODEL_DIR = args.model_dir
    print(f"模型目录: {MODEL_DIR}\n")

    tests = [
        ("_resolve_torch_device", test_resolve_torch_device),
        ("NSFW Filter NPU", test_nsfw_filter_npu),
        ("OCR NPU", test_ocr_npu),
        ("Image Captioning NPU", test_image_captioning_npu),
        ("Multigranularity Description NPU", test_multigranularity_description_npu),
        ("Temporal Structure (EVENT_CHAIN) NPU", test_temporal_structure_npu),
        ("Action Scene Pipeline NPU", test_action_scene_pipeline_npu),
        ("Video Partition (SEMANTIC) NPU", test_video_partition_device_npu),
        ("Scaffold Construction device", test_scaffold_construction_device_npu),
    ]

    results = []
    for idx, (name, test_fn) in enumerate(tests, start=1):
        if args.test and idx not in args.test:
            continue
        try:
            test_fn()
            results.append((name, "PASS"))
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()
            results.append((name, f"FAIL: {e}"))
            print()

    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    for name, status in results:
        icon = "+" if status == "PASS" else "x"
        print(f"  {icon} {name}: {status}")

    passed = sum(1 for _, s in results if s == "PASS")
    total = len(results)
    print(f"\n  总计: {passed}/{total} 通过")


if __name__ == "__main__":
    main()

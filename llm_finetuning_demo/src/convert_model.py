#!/usr/bin/env python3
"""
Convert safetensors to PyTorch bin format with progress tracking
"""

import os
import sys
import time
from pathlib import Path

# Disable HuggingFace progress bars to use our own
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def convert_model():
    source_path = "/mnt/e/Download/models/modelscope/Qwen3-0.6B"
    target_path = os.path.expanduser("~/models/Qwen3-0.6B")
    
    print("=" * 70)
    print("🔄 Converting Qwen3-0.6B from Safetensors to PyTorch Bin format")
    print("=" * 70)
    print(f"Source: {source_path}")
    print(f"Target: {target_path}")
    print()
    
    # Create target directory
    Path(target_path).mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("📥 Loading model from safetensors...")
    print("   (This may take 10-15 minutes on CPU)")
    start_time = time.time()
    
    model = AutoModelForCausalLM.from_pretrained(
        source_path,
        local_files_only=True,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=False,
    )
    
    load_time = time.time() - start_time
    print(f"✅ Model loaded in {load_time:.1f} seconds")
    
    # Get model size
    param_count = sum(p.numel() for p in model.parameters())
    model_size_mb = param_count * 4 / (1024 ** 2)  # float32 = 4 bytes
    print(f"   Parameters: {param_count / 1e6:.0f}M")
    print(f"   Model size: ~{model_size_mb:.0f}MB (float32)")
    print()
    
    # Save as bin format
    print("💾 Saving model in PyTorch bin format...")
    print("   Saving pytorch_model.bin...")
    
    save_start = time.time()
    model.save_pretrained(
        target_path,
        safe_serialization=False,  # Use PyTorch format
        max_shard_size="2GB",  # Single file
    )
    save_time = time.time() - save_start
    
    print(f"✅ Model saved in {save_time:.1f} seconds")
    print()
    
    # Copy tokenizer files (small, fast)
    print("📋 Copying tokenizer files...")
    tokenizer_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "config.json",
        "generation_config.json",
    ]
    
    for filename in tokenizer_files:
        src = Path(source_path) / filename
        dst = Path(target_path) / filename
        if src.exists():
            import shutil
            shutil.copy2(src, dst)
            print(f"   ✅ {filename}")
    
    print()
    print("=" * 70)
    print("✅ Conversion completed!")
    print("=" * 70)
    print(f"Model location: {target_path}")
    print()
    
    # List files
    print("📁 Files in target directory:")
    for f in sorted(Path(target_path).iterdir()):
        size = f.stat().st_size / (1024**2)  # MB
        print(f"   {f.name:40s} {size:>8.1f} MB")
    
    total_time = time.time() - start_time
    print()
    print(f"⏱️  Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    return target_path

if __name__ == "__main__":
    try:
        target = convert_model()
        print(f"\n🎯 Ready for training!")
        print(f"   Use: --model_name_or_path {target}")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Conversion failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

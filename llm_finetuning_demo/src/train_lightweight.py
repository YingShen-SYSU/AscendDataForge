#!/usr/bin/env python3
"""
轻量级训练脚本 - 针对低内存环境优化
"""

import os
import sys
import gc
import torch
import logging
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("=" * 70)
    logger.info("Qwen3-0.6B 轻量级训练 (内存优化)")
    logger.info("=" * 70)
    
    model_path = "/mnt/c/WorkSpace/Download/Models/Qwen3-0.6B"
    data_path = "/mnt/c/WorkSpace/mindsdk-referenceapps/AscendDataForge/llm_finetuning_demo/data/processed/train_processed.jsonl"
    output_dir = "/mnt/c/WorkSpace/mindsdk-referenceapps/AscendDataForge/llm_finetuning_demo/output/lightweight_model"
    
    # 加载数据
    logger.info("📊 加载数据...")
    import json
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    logger.info(f"✅ 加载了 {len(data)} 条数据")
    
    dataset = Dataset.from_list(data)
    
    # 加载tokenizer
    logger.info("🔤 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 关键优化：使用低内存模式加载
    logger.info("🏗️  加载模型 (低内存模式)...")
    logger.info("   使用 float32 + low_cpu_mem_usage=True (CPU模式)")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,  # CPU模式使用float32
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,  # 关键：延迟加载权重
    )
    
    # 立即启用梯度检查点以节省内存
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
    
    logger.info("✅ 模型加载完成")
    
    # LoRA配置
    logger.info("🔧 配置LoRA...")
    lora_config = LoraConfig(
        r=4,  # 减小rank以节省内存
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],  # 减少目标模块
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 格式化数据
    def format_prompts(example):
        messages = example["messages"]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}
    
    logger.info("📝 格式化数据...")
    dataset = dataset.map(format_prompts)
    
    # 训练参数 - 极度节省内存
    training_args = SFTConfig(
        output_dir=output_dir,
        max_steps=1,  # 快速验证模式 - 只训练1步
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        logging_steps=1,
        save_steps=1,
        save_total_limit=1,
        max_grad_norm=0.3,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        max_length=128,
        use_cpu=True,
    )
    
    # 创建训练器
    logger.info("🏋️  初始化训练器...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    
    # 清理垃圾回收
    gc.collect()
    
    # 开始训练
    logger.info("\n" + "=" * 70)
    logger.info("🚀 开始训练!")
    logger.info("=" * 70)
    
    train_result = trainer.train()
    
    # 保存模型
    logger.info("\n💾 保存模型...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 保存指标
    metrics = train_result.metrics
    trainer.save_metrics("train", metrics)
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ 训练完成!")
    logger.info("=" * 70)
    logger.info(f"模型保存位置: {output_dir}")
    logger.info(f"最终损失: {metrics.get('train_loss', 'N/A')}")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"训练失败: {e}", exc_info=True)
        sys.exit(1)

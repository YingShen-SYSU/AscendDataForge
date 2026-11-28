#!/usr/bin/env python3
"""
优化版训练脚本 - 针对CPU环境优化
"""

import os
import sys
import torch
import logging
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def main():
    logger.info("=" * 70)
    logger.info("Qwen3-0.6B 优化版训练 (CPU)")
    logger.info("=" * 70)
    
    # 配置
    model_path = "/mnt/e/Download/models/modelscope/Qwen3-0.6B"
    data_path = "data/processed/train_processed.jsonl"
    output_dir = "output/real_model_v2"
    
    logger.info(f"模型路径: {model_path}")
    logger.info(f"数据路径: {data_path}")
    logger.info(f"输出目录: {output_dir}")
    
    # 加载数据
    logger.info("\n📊 加载数据...")
    import json
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    
    logger.info(f"✅ 加载了 {len(data)} 条数据")
    
    # 创建dataset
    dataset = Dataset.from_list(data)
    
    # 加载tokenizer (较快)
    logger.info("\n🔤 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    logger.info(f"✅ Tokenizer加载完成 (词汇表大小: {len(tokenizer)})")
    
    # 加载模型 - 使用优化设置
    logger.info("\n🏗️  加载模型 (这需要几分钟)...")
    logger.info("   使用float32精度，禁用device_map以加速CPU加载")
    
    # 关键优化：不使用device_map，直接加载到CPU
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=False,  # 禁用以加速加载
    )
    
    logger.info(f"✅ 模型加载完成")
    logger.info(f"   参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    
    # 配置LoRA
    logger.info("\n🔧 配置LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 应用chat template的函数
    def format_prompts(examples):
        texts = []
        for messages in examples["messages"]:
            text = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}
    
    logger.info("\n📝 格式化数据...")
    dataset = dataset.map(format_prompts, batched=True)
    
    # 数据整理器 - 只在assistant回复上计算loss
    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )
    
    # 训练参数
    logger.info("\n⚙️  配置训练参数...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=2,
        logging_steps=2,
        save_steps=6,
        save_total_limit=1,
        max_grad_norm=1.0,
        report_to="none",
        remove_unused_columns=False,
    )
    
    # 创建训练器
    logger.info("\n🏋️  初始化训练器...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        max_seq_length=256,
        data_collator=collator,
    )
    
    # 开始训练
    logger.info("\n" + "=" * 70)
    logger.info("🚀 开始训练!")
    logger.info("=" * 70)
    
    train_result = trainer.train()
    
    # 保存模型
    logger.info("\n💾 保存模型...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 保存训练指标
    metrics = train_result.metrics
    trainer.save_metrics("train", metrics)
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ 训练完成!")
    logger.info("=" * 70)
    logger.info(f"模型保存位置: {output_dir}")
    logger.info(f"训练步数: {metrics.get('train_runtime', 'N/A')}")
    logger.info(f"训练损失: {metrics.get('train_loss', 'N/A')}")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"训练失败: {e}", exc_info=True)
        sys.exit(1)

#!/usr/bin/env python3
"""
使用原生Trainer的轻量级训练脚本
不依赖SFTTrainer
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
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def tokenize_function(examples, tokenizer, max_length=128):
    """Tokenize the texts."""
    messages_list = examples["messages"]
    texts = []
    for messages in messages_list:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    
    # Tokenize
    result = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )
    result["labels"] = result["input_ids"].copy()
    return result

def main():
    logger.info("=" * 70)
    logger.info("Qwen3-0.6B 原生Trainer训练")
    logger.info("=" * 70)
    
    model_path = "/root/models/Qwen3-0.6B"
    data_path = "data/processed/train_processed.jsonl"
    output_dir = "output/trainer_model"
    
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
    
    # 加载模型
    logger.info("🏗️  加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    
    logger.info("✅ 模型加载完成")
    
    # LoRA配置
    logger.info("🔧 配置LoRA...")
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Tokenize数据集
    logger.info("📝 Tokenizing数据...")
    dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length=128),
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    # 数据整理器
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # 因果语言模型
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        warmup_steps=2,
        logging_steps=3,
        save_steps=6,
        save_total_limit=1,
        max_grad_norm=0.3,
        report_to="none",
        dataloader_num_workers=0,
    )
    
    # 创建训练器
    logger.info("🏋️  初始化训练器...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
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

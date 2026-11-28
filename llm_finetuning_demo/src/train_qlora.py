#!/usr/bin/env python3
"""
QLoRA 4-bit量化训练脚本
针对低内存环境优化 (3.8GB RAM)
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
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("=" * 70)
    logger.info("Qwen3-0.6B QLoRA 4-bit量化训练")
    logger.info("=" * 70)
    
    model_path = "/root/models/Qwen3-0.6B"
    data_path = "data/processed/train_processed.jsonl"
    output_dir = "output/qlora_model"
    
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
    
    # 4-bit量化配置
    logger.info("🔧 配置4-bit量化...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,  # 嵌套量化节省更多内存
        bnb_4bit_quant_type="nf4",  # 4-bit Normal Float
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    # 加载模型 (4-bit量化)
    logger.info("🏗️  加载模型 (4-bit量化)...")
    logger.info("   预计内存占用: ~600MB (对比原2.4GB)")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="cpu",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    
    logger.info("✅ 模型加载完成")
    
    # 为量化模型准备
    logger.info("🔧 准备量化模型...")
    model = prepare_model_for_kbit_training(model)
    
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
    def tokenize_function(examples):
        messages_list = examples["messages"]
        texts = []
        for messages in messages_list:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)
        
        result = tokenizer(
            texts,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors=None,
        )
        result["labels"] = result["input_ids"].copy()
        return result
    
    logger.info("📝 Tokenizing数据...")
    dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    # 数据整理器
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # 训练参数 - 极度保守
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=2,
        logging_steps=2,
        save_steps=6,
        save_total_limit=1,
        max_grad_norm=0.5,
        report_to="none",
        dataloader_num_workers=0,
        # 内存优化关键设置
        fp16=False,  # 4-bit模型使用float16计算，但不需要开启fp16训练
        optim="adamw_torch",
        group_by_length=False,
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
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 开始训练
    logger.info("\n" + "=" * 70)
    logger.info("🚀 开始训练!")
    logger.info("=" * 70)
    logger.info("训练配置:")
    logger.info(f"   Epochs: 3")
    logger.info(f"   Batch size: 1")
    logger.info(f"   Gradient accumulation: 4")
    logger.info(f"   Learning rate: 2e-4")
    logger.info(f"   Max seq length: 128")
    logger.info(f"   Quantization: 4-bit NF4")
    logger.info("")
    
    train_result = trainer.train()
    
    # 保存模型
    logger.info("\n💾 保存模型...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 保存训练报告
    metrics = train_result.metrics
    trainer.save_metrics("train", metrics)
    
    # 创建详细报告
    report = {
        "model_name": "Qwen/Qwen3-0.6B",
        "training_method": "QLoRA 4-bit",
        "num_examples": len(data),
        "epochs": 3,
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "effective_batch_size": 4,
        "learning_rate": 2e-4,
        "max_seq_length": 128,
        "lora_config": {
            "r": 4,
            "alpha": 8,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
        },
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "float16",
        },
        "final_loss": metrics.get("train_loss"),
        "training_time_seconds": metrics.get("train_runtime"),
        "training_time_minutes": metrics.get("train_runtime", 0) / 60 if metrics.get("train_runtime") else None,
        "output_dir": output_dir,
        "status": "completed",
    }
    
    import json
    with open(Path(output_dir) / "training_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ 训练完成!")
    logger.info("=" * 70)
    logger.info(f"📁 模型保存位置: {output_dir}")
    logger.info(f"📊 最终损失: {metrics.get('train_loss', 'N/A')}")
    logger.info(f"⏱️  训练时间: {metrics.get('train_runtime', 0)/60:.1f} 分钟" if metrics.get("train_runtime") else "")
    logger.info(f"📄 详细报告: {output_dir}/training_report.json")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"训练失败: {e}", exc_info=True)
        sys.exit(1)

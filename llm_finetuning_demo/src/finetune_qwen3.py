#!/usr/bin/env python3
"""
Fine-tuning script for Qwen3-0.6B using SFTTrainer from TRL.

This script supports:
- LoRA for parameter-efficient fine-tuning
- Conversation format data with chat template
- Memory optimization for small models
- Checkpoint saving and resuming
- Proper loss calculation only on assistant responses
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    set_seed,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-0.6B with LoRA using SFTTrainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Data arguments
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the processed JSONL file with conversation format",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for the fine-tuned model",
    )
    
    # Model arguments
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Model name or path to the base model",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=True,
        help="Trust remote code when loading the model",
    )
    
    # Training arguments
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=4,
        help="Batch size per device for training",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
        help="Number of gradient accumulation steps",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate for training",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Warmup ratio for learning rate scheduler",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    # LoRA arguments
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank (r)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha parameter",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout rate",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        help="Target modules for LoRA",
    )
    
    # Memory optimization arguments
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=True,
        help="Use bfloat16 precision for training",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=False,
        help="Use float16 precision for training (use if bf16 not supported)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing for memory efficiency",
    )
    parser.add_argument(
        "--use_8bit",
        action="store_true",
        default=False,
        help="Use 8-bit quantization for base model",
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        default=False,
        help="Use 4-bit quantization for base model",
    )
    
    # Checkpoint arguments
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=100,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Log every N steps",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=3,
        help="Maximum number of checkpoints to keep",
    )
    
    # Data processing arguments
    parser.add_argument(
        "--response_template",
        type=str,
        default="<|im_start|>assistant\n",
        help="Template to identify assistant responses for loss calculation",
    )
    
    return parser.parse_args()


def load_dataset(data_path: str) -> Dataset:
    """
    Load dataset from JSONL file.
    
    Expected format:
    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    """
    logger.info(f"Loading dataset from: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    data = []
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if "messages" not in item:
                        logger.warning(f"Line {line_num}: Missing 'messages' key, skipping")
                        continue
                    if not isinstance(item["messages"], list):
                        logger.warning(f"Line {line_num}: 'messages' is not a list, skipping")
                        continue
                    data.append(item)
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num}: JSON decode error - {e}")
                    continue
    except Exception as e:
        raise RuntimeError(f"Error reading data file: {e}")
    
    if not data:
        raise ValueError("No valid data found in the file")
    
    logger.info(f"Loaded {len(data)} examples")
    return Dataset.from_list(data)


def format_conversation(example: Dict, tokenizer) -> Dict[str, str]:
    """
    Format conversation using the model's chat template.
    
    Args:
        example: Dictionary with 'messages' key containing conversation
        tokenizer: The tokenizer with chat template
        
    Returns:
        Dictionary with 'text' key containing formatted conversation
    """
    messages = example.get("messages", [])
    
    if not messages:
        return {"text": ""}
    
    try:
        # Apply chat template to convert messages to text
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}
    except Exception as e:
        logger.warning(f"Error applying chat template: {e}")
        # Fallback: manual formatting
        text = ""
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        return {"text": text}


def load_model_and_tokenizer(args):
    """
    Load the model and tokenizer with appropriate configurations.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading model: {args.model_name_or_path}")
    
    # Determine torch dtype
    if args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        torch_dtype = torch.bfloat16
        logger.info("Using bfloat16 precision")
    elif args.fp16:
        torch_dtype = torch.float16
        logger.info("Using float16 precision")
    else:
        torch_dtype = torch.float32
        logger.info("Using float32 precision")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        padding_side="right",
    )
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f"Set pad_token to eos_token: {tokenizer.pad_token}")
    
    # Prepare quantization config if needed
    quantization_config = None
    if args.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        logger.info("Using 4-bit quantization")
    elif args.use_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        logger.info("Using 8-bit quantization")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
        quantization_config=quantization_config,
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else None,
    )
    
    logger.info(f"Model loaded on device: {next(model.parameters()).device}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    return model, tokenizer


def setup_lora_config(args):
    """
    Setup LoRA configuration.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        LoraConfig object
    """
    logger.info("Setting up LoRA configuration")
    logger.info(f"  - r: {args.lora_r}")
    logger.info(f"  - alpha: {args.lora_alpha}")
    logger.info(f"  - dropout: {args.lora_dropout}")
    logger.info(f"  - target_modules: {args.lora_target_modules}")
    
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        task_type="CAUSAL_LM",
        bias="none",
        inference_mode=False,
    )
    
    return lora_config


def setup_training_arguments(args):
    """
    Setup training arguments for SFTTrainer.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        TrainingArguments object
    """
    logger.info("Setting up training arguments")
    
    # Determine fp16/bf16 based on device capabilities
    fp16 = args.fp16
    bf16 = args.bf16
    
    if bf16 and torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported():
            logger.warning("BF16 not supported on this device, falling back to FP16")
            bf16 = False
            fp16 = True
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        seed=args.seed,
        report_to="none",  # Disable wandb/tensorboard by default
        remove_unused_columns=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        # For resuming from checkpoint
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    
    return training_args


def main():
    """Main training function."""
    args = parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("Qwen3-0.6B Fine-tuning with LoRA")
    logger.info("=" * 60)
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Number of epochs: {args.num_epochs}")
    logger.info(f"Batch size: {args.per_device_train_batch_size}")
    logger.info(f"Gradient accumulation: {args.gradient_accumulation_steps}")
    logger.info(f"Effective batch size: {args.per_device_train_batch_size * args.gradient_accumulation_steps}")
    logger.info("=" * 60)
    
    try:
        # Load dataset
        dataset = load_dataset(args.data_path)
        
        # Load model and tokenizer
        model, tokenizer = load_model_and_tokenizer(args)
        
        # Format dataset using chat template
        logger.info("Formatting conversations with chat template")
        dataset = dataset.map(
            lambda x: format_conversation(x, tokenizer),
            remove_columns=dataset.column_names,
            desc="Formatting conversations",
        )
        
        # Filter out empty texts
        dataset = dataset.filter(lambda x: len(x.get("text", "")) > 0)
        logger.info(f"Dataset size after filtering: {len(dataset)}")
        
        # Setup LoRA configuration
        lora_config = setup_lora_config(args)
        
        # Setup training arguments
        training_args = setup_training_arguments(args)
        
        # Create data collator for completion only LM
        # This ensures we only compute loss on assistant responses
        logger.info(f"Using response template: {args.response_template}")
        
        # Encode the response template
        response_template_ids = tokenizer.encode(
            args.response_template,
            add_special_tokens=False,
        )
        
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=response_template_ids,
            tokenizer=tokenizer,
            mlm=False,
        )
        
        # Initialize SFTTrainer
        logger.info("Initializing SFTTrainer")
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=training_args,
            peft_config=lora_config,
            max_seq_length=args.max_seq_length,
            data_collator=data_collator,
            dataset_text_field="text",
        )
        
        # Log training info
        logger.info(f"Number of trainable parameters: {trainer.get_num_trainable_parameters():,}")
        logger.info(f"Total samples: {len(dataset)}")
        logger.info(f"Steps per epoch: {len(dataset) // (args.per_device_train_batch_size * args.gradient_accumulation_steps)}")
        
        # Train
        logger.info("Starting training...")
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        
        # Save final model
        logger.info("Saving final model...")
        final_output_dir = os.path.join(args.output_dir, "final_model")
        os.makedirs(final_output_dir, exist_ok=True)
        
        # Save the LoRA adapter
        trainer.save_model(final_output_dir)
        
        # Save tokenizer
        tokenizer.save_pretrained(final_output_dir)
        
        logger.info(f"Model saved to: {final_output_dir}")
        
        # Optionally merge and save full model
        logger.info("Merging LoRA weights with base model...")
        try:
            # Load the PEFT model
            merged_model = trainer.model.merge_and_unload()
            merged_output_dir = os.path.join(args.output_dir, "merged_model")
            os.makedirs(merged_output_dir, exist_ok=True)
            
            # Save merged model
            merged_model.save_pretrained(merged_output_dir)
            tokenizer.save_pretrained(merged_output_dir)
            
            logger.info(f"Merged model saved to: {merged_output_dir}")
        except Exception as e:
            logger.warning(f"Could not merge and save model: {e}")
        
        logger.info("Training completed successfully!")
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Value error: {e}")
        sys.exit(1)
    except RuntimeError as e:
        logger.error(f"Runtime error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

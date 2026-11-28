# LLM Fine-tuning Demo with AscendDataForge

A complete end-to-end demonstration of using AscendDataForge for data processing and transformers for fine-tuning Qwen3-0.6B model.

## Overview

This project demonstrates a complete LLM fine-tuning workflow:

1. **Data Processing**: Uses AscendDataForge's skill-based pipeline to clean, filter, and prepare training data
2. **Model Fine-tuning**: Fine-tunes Qwen3-0.6B using TRL's SFTTrainer with LoRA
3. **End-to-End Integration**: Seamlessly connects both phases with a single command

## Architecture

```
Raw Data (JSONL)
       ↓
┌─────────────────────┐
│ AscendDataForge     │
│ - Load data         │
│ - Remove duplicates │
│ - Filter by quality │
│ - Count tokens      │
│ - Normalize text    │
│ - Save processed    │
└─────────────────────┘
       ↓
Processed Data (JSONL)
       ↓
┌─────────────────────┐
│ Transformers + TRL  │
│ - Load Qwen3-0.6B   │
│ - Apply LoRA        │
│ - SFT Training      │
│ - Save adapter      │
└─────────────────────┘
       ↓
Fine-tuned Model
```

## Features

- **Skill-based Data Processing**: Leverages AscendDataForge's skill system via `execute_pipeline`
- **Production-Ready Pipeline**: YAML-configurable data processing with validation
- **Efficient Fine-tuning**: LoRA for parameter-efficient training (only ~0.44% trainable parameters)
- **Conversation Format**: Native support for chat/instruction format data
- **Memory Optimized**: Gradient checkpointing, mixed precision (bf16/fp16), and quantization support
- **Checkpoint Resuming**: Can resume training from checkpoints
- **Comprehensive Logging**: Detailed execution reports and progress tracking

## Prerequisites

### Hardware Requirements

- **Minimum**: 8GB VRAM (for LoRA fine-tuning with bf16)
- **Recommended**: 16GB+ VRAM (for faster training with larger batch sizes)
- **CPU-only**: Possible but very slow (not recommended for training)

### Software Requirements

- Python 3.8+
- CUDA 11.8+ (for GPU support)
- Git

## Installation

1. **Clone the repository** (if not already in the AscendDataForge directory):
```bash
cd /mnt/e/Nodel/ExerciseProject/mindsdk-referenceapps/AscendDataForge/llm_finetuning_demo
```

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

**Note**: For CUDA support, you may need to install PyTorch separately:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Project Structure

```
llm_finetuning_demo/
├── config/
│   ├── data_pipeline.yaml       # AscendDataForge pipeline configuration
│   └── training_config.json     # Training hyperparameters
├── data/
│   ├── sample_train.jsonl       # Sample training data (24 examples)
│   └── processed/               # Processed data output directory
├── src/
│   ├── run_data_pipeline.py     # Skill-based pipeline execution script
│   └── finetune_qwen3.py        # Qwen3 fine-tuning script
├── output/                      # Model output directory
├── reports/                     # Execution reports
├── run_full_pipeline.py         # End-to-end integration script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Quick Start

### Option 1: Run Complete Pipeline

Execute the entire workflow (data processing + fine-tuning) with one command:

```bash
python run_full_pipeline.py \
    --pipeline-config config/data_pipeline.yaml \
    --train-config config/training_config.json \
    --output-dir output
```

### Option 2: Step-by-Step Execution

#### Step 1: Data Processing

Process your training data using AscendDataForge:

```bash
# List available operations
python src/run_data_pipeline.py list

# Describe a specific operation
python src/run_data_pipeline.py describe --name text_loading

# Run the pipeline
python src/run_data_pipeline.py run \
    --config config/data_pipeline.yaml \
    --output reports/pipeline_report.json
```

#### Step 2: Model Fine-tuning

Fine-tune Qwen3-0.6B on the processed data:

```bash
python src/finetune_qwen3.py \
    --data_path data/processed/train_processed.jsonl \
    --output_dir output/model \
    --num_epochs 3 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4
```

Resume from checkpoint:
```bash
python src/finetune_qwen3.py \
    --data_path data/processed/train_processed.jsonl \
    --output_dir output/model \
    --resume_from_checkpoint output/model/checkpoint-100
```

## Usage Examples

### Example 1: Only Run Data Processing

```bash
python run_full_pipeline.py \
    --pipeline-config config/data_pipeline.yaml \
    --skip-training
```

### Example 2: Skip Data Processing (Use Existing Data)

```bash
python run_full_pipeline.py \
    --train-config config/training_config.json \
    --skip-data-processing \
    --output-dir output
```

### Example 3: Custom Configuration

```bash
python run_full_pipeline.py \
    --pipeline-config config/data_pipeline.yaml \
    --train-config config/training_config.json \
    --data-dir my_data \
    --output-dir my_output \
    --resume-from_checkpoint my_output/model/checkpoint-100
```

## Pipeline Configuration

### Data Pipeline (YAML)

The data pipeline configuration (`config/data_pipeline.yaml`) defines the processing steps:

```yaml
global:
  logging_level: info
  temp_dir: ./temp
  cache_dir: ./cache

pipeline:
  operations:
    - name: text_loading
      params:
        data_paths: ["./data/sample_train.jsonl"]
        format: "jsonl"

    - name: exact_duplicate_removal
      params:
        text_key: "messages"

    - name: quality_based_filter
      params:
        quality_threshold: 0.6

    - name: token_count_mapping
      params:
        input_text_key: "text"
        tokenizer: "whitespace"
        output_key: "token_count"

    - name: text_saving
      params:
        output_path: "./data/processed/train_processed.jsonl"
        format: "jsonl"

resources:
  cpu: 2
  memory: 4GB
```

**Available Operations:**

| Operation | Description |
|-----------|-------------|
| `text_loading` | Load text data from JSON/JSONL/CSV |
| `exact_duplicate_removal` | Remove exact duplicate entries |
| `quality_based_filter` | Filter by quality score threshold |
| `token_count_mapping` | Count tokens using various tokenizers |
| `whitespace_normalization_mapping` | Normalize whitespace characters |
| `text_saving` | Save processed data to file |

### Training Configuration (JSON)

The training configuration (`config/training_config.json`) specifies hyperparameters:

```json
{
  "model_name": "Qwen/Qwen3-0.6B",
  "num_epochs": 3,
  "batch_size": 4,
  "gradient_accumulation_steps": 8,
  "learning_rate": 2e-4,
  "max_seq_length": 2048,
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "warmup_ratio": 0.1,
  "weight_decay": 0.01,
  "bf16": true,
  "gradient_checkpointing": true,
  "save_steps": 100,
  "logging_steps": 10
}
```

## Data Format

### Input Format (Conversation)

The training data should be in JSONL format with conversation structure:

```json
{"messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Python?"},
    {"role": "assistant", "content": "Python is a programming language..."}
]}
```

**Supported Roles:**
- `system`: System prompt/instructions
- `user`: User input/query
- `assistant`: Model response (only these are used for loss calculation)

### Output Format

The fine-tuned model includes:
- LoRA adapter weights (`adapter_model.safetensors`)
- Adapter configuration (`adapter_config.json`)
- Tokenizer files
- Training state (checkpoints)

## Using the Fine-tuned Model

After training, load and use your model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    torch_dtype="auto",
    device_map="auto"
)

# Load adapter
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = PeftModel.from_pretrained(base_model, "output/model/final_model")

# Generate response
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
]

inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt")
outputs = model.generate(inputs, max_new_tokens=100)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

## Memory Optimization Tips

### For Limited VRAM (8GB)

```bash
# Use 4-bit quantization
python src/finetune_qwen3.py \
    --data_path data/processed/train_processed.jsonl \
    --output_dir output/model \
    --use_4bit \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16
```

### For CPU Training

```bash
# Note: Very slow, only for testing
python src/finetune_qwen3.py \
    --data_path data/processed/train_processed.jsonl \
    --output_dir output/model \
    --no_cuda \
    --num_epochs 1
```

## Troubleshooting

### Issue: CUDA Out of Memory

**Solution:**
- Reduce `per_device_train_batch_size` (try 1 or 2)
- Increase `gradient_accumulation_steps`
- Enable 4-bit quantization with `--use_4bit`
- Enable gradient checkpointing (already enabled by default)

### Issue: ImportError for ray

**Solution:**
```bash
pip install ray[data]>=2.9.0
```

### Issue: Model download fails

**Solution:**
```bash
# Pre-download the model
python -c "from transformers import AutoModel; AutoModel.from_pretrained('Qwen/Qwen3-0.6B')"
```

### Issue: Pipeline validation fails

**Solution:**
Check your YAML syntax and ensure all required parameters are provided:
```bash
python src/run_data_pipeline.py describe --name <operation_name>
```

## Performance Benchmarks

**Hardware**: NVIDIA RTX 4090 (24GB VRAM)

| Configuration | Batch Size | Time per Epoch | VRAM Usage |
|---------------|------------|----------------|------------|
| LoRA (r=16, bf16) | 4 | ~2 min | ~8GB |
| LoRA (r=16, 8-bit) | 4 | ~3 min | ~6GB |
| LoRA (r=16, 4-bit) | 4 | ~4 min | ~4GB |
| Full Fine-tuning | 2 | ~5 min | ~12GB |

*Based on 24 training examples with max_seq_length=2048*

## References

- [AscendDataForge Documentation](../README.md)
- [Qwen3 Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [TRL Documentation](https://huggingface.co/docs/trl/index)
- [PEFT Documentation](https://huggingface.co/docs/peft/index)

## License

This demo project follows the same license as AscendDataForge.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

- Qwen team for the excellent Qwen3 models
- Hugging Face for Transformers, TRL, and PEFT libraries
- Ray team for the distributed computing framework

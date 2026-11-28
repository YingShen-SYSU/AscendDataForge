#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
End-to-End Integration Script: Data Processing + Model Fine-tuning

This script orchestrates the complete workflow from data processing to model
fine-tuning using AscendDataForge and Qwen3 models.

Usage:
    python run_full_pipeline.py
    python run_full_pipeline.py --pipeline-config config/data_pipeline.yaml
    python run_full_pipeline.py --skip-data-processing
    python run_full_pipeline.py --skip-training

Author: AscendDataForge Team
"""

import os
import sys
import json
import yaml
import argparse
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass, asdict

# Add the llm_finetuning_demo directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from run_data_pipeline import run_data_pipeline, create_default_pipeline_config, DataPipelineRunner
    from finetune_qwen3 import run_fine_tuning, TrainingConfig, verify_model_output
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please ensure run_data_pipeline.py and finetune_qwen3.py are in the same directory")
    sys.exit(1)


@dataclass
class PipelineConfig:
    """Configuration for the full pipeline."""
    pipeline_config_path: str = "config/data_pipeline.yaml"
    train_config_path: str = "config/training_config.json"
    data_dir: str = "data"
    output_dir: str = "output"
    skip_data_processing: bool = False
    skip_training: bool = False


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description="End-to-End Data Processing and Model Fine-tuning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline with default configs
  python run_full_pipeline.py
  
  # Use custom config files
  python run_full_pipeline.py --pipeline-config my_pipeline.yaml --train-config my_train.json
  
  # Skip data processing, use existing processed data
  python run_full_pipeline.py --skip-data-processing
  
  # Only run data processing
  python run_full_pipeline.py --skip-training
  
  # Custom directories
  python run_full_pipeline.py --data-dir /path/to/data --output-dir /path/to/output
        """
    )
    
    parser.add_argument(
        "--pipeline-config",
        type=str,
        default="config/data_pipeline.yaml",
        help="Path to pipeline YAML config (default: config/data_pipeline.yaml)"
    )
    
    parser.add_argument(
        "--train-config",
        type=str,
        default="config/training_config.json",
        help="Path to training config JSON (default: config/training_config.json)"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing raw data (default: data/)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for models (default: output/)"
    )
    
    parser.add_argument(
        "--skip-data-processing",
        action="store_true",
        help="Skip pipeline and use existing processed data"
    )
    
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Only run data processing, skip training"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose output (default: True)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable verbose output"
    )
    
    return parser


def print_header(text: str):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_section(text: str):
    """Print a formatted section header."""
    print(f"\n{'─' * 70}")
    print(f"  {text}")
    print("─" * 70)


def print_step(step_num: int, total: int, text: str):
    """Print a step indicator."""
    print(f"\n[Step {step_num}/{total}] {text}")


def print_success(text: str):
    """Print a success message."""
    print(f"  ✓ {text}")


def print_error(text: str):
    """Print an error message."""
    print(f"  ✗ {text}")


def print_info(text: str):
    """Print an info message."""
    print(f"  ℹ {text}")


def load_config_file(config_path: str, verbose: bool = True) -> Dict:
    """
    Load a configuration file (YAML or JSON).
    
    Args:
        config_path: Path to the configuration file
        verbose: Whether to print info messages
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file format is unsupported
    """
    config_path_obj = Path(config_path)
    
    if not config_path_obj.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path_obj.suffix in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path_obj.suffix == '.json':
            config = json.load(f)
        else:
            # Try YAML first, then JSON
            try:
                config = yaml.safe_load(f)
            except yaml.YAMLError:
                f.seek(0)
                config = json.load(f)
    
    if verbose:
        print_success(f"Loaded config: {config_path}")
    
    return config


def create_default_training_config(output_path: str) -> str:
    """
    Create a default training configuration file.
    
    Args:
        output_path: Path where to save the config
        
    Returns:
        Path to the created config file
    """
    default_config = {
        "model_name": "Qwen/Qwen3-0.6B",
        "num_epochs": 3,
        "batch_size": 4,
        "learning_rate": 2e-4,
        "max_seq_length": 2048,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "gradient_accumulation_steps": 4,
        "warmup_steps": 5,
        "weight_decay": 0.01,
        "seed": 3407
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(default_config, f, indent=2)
    
    return output_path


def verify_processed_data(data_path: str, verbose: bool = True) -> bool:
    """
    Verify that processed data exists and is valid.
    
    Args:
        data_path: Path to the processed data
        verbose: Whether to print info messages
        
    Returns:
        True if data exists and is valid
    """
    data_path_obj = Path(data_path)
    
    if not data_path_obj.exists():
        if verbose:
            print_error(f"Processed data not found: {data_path}")
        return False
    
    # Check if file has content
    if data_path_obj.is_file():
        size = data_path_obj.stat().st_size
        if size == 0:
            if verbose:
                print_error(f"Processed data file is empty: {data_path}")
            return False
        if verbose:
            print_success(f"Processed data verified: {data_path} ({size / 1024:.2f} KB)")
    else:
        # Directory
        files = list(data_path_obj.iterdir())
        if not files:
            if verbose:
                print_error(f"Processed data directory is empty: {data_path}")
            return False
        if verbose:
            print_success(f"Processed data verified: {data_path} ({len(files)} files)")
    
    return True


def run_full_pipeline(config: PipelineConfig, verbose: bool = True) -> Dict[str, Any]:
    """
    Run the complete end-to-end pipeline.
    
    Args:
        config: Pipeline configuration
        verbose: Whether to print progress messages
        
    Returns:
        Dictionary containing execution results and summary
    """
    start_time = datetime.now()
    
    results = {
        'success': False,
        'data_processing': None,
        'training': None,
        'start_time': start_time.isoformat(),
        'end_time': None,
        'duration_seconds': None,
        'error': None
    }
    
    try:
        # =====================================================================
        # STEP 1: Load Configuration
        # =====================================================================
        print_step(1, 5, "Loading Configuration")
        
        # Create default configs if they don't exist
        if not os.path.exists(config.train_config_path):
            print_info(f"Training config not found, creating default: {config.train_config_path}")
            create_default_training_config(config.train_config_path)
        
        # Load pipeline config
        pipeline_config = None
        if not config.skip_data_processing:
            if os.path.exists(config.pipeline_config_path):
                pipeline_config = load_config_file(config.pipeline_config_path, verbose=verbose)
            else:
                print_info(f"Pipeline config not found, will use default: {config.pipeline_config_path}")
        
        # Load training config
        train_config = load_config_file(config.train_config_path, verbose=verbose)
        
        # Update training config with output directory
        train_config['output_dir'] = config.output_dir
        
        print_success("Configuration loaded successfully")
        
        # =====================================================================
        # STEP 2: Execute Data Processing Pipeline
        # =====================================================================
        processed_data_path = None
        
        if config.skip_data_processing:
            print_step(2, 5, "Skipping Data Processing (as requested)")
            
            # Try to find existing processed data
            # First check the pipeline config for output path
            if pipeline_config:
                for op in pipeline_config.get('pipeline', {}).get('operations', []):
                    if isinstance(op, dict) and 'saving' in op.get('name', '').lower():
                        processed_data_path = op.get('params', {}).get('output_path')
                        break
            
            # Default fallback
            if not processed_data_path:
                processed_data_path = os.path.join(config.data_dir, "processed", "train_processed.jsonl")
            
            if not verify_processed_data(processed_data_path, verbose=verbose):
                raise FileNotFoundError(
                    f"Processed data not found at {processed_data_path}. "
                    f"Run without --skip-data-processing first."
                )
            
            results['data_processing'] = {
                'success': True,
                'skipped': True,
                'output_path': processed_data_path
            }
            
        else:
            print_step(2, 5, "Executing Data Processing Pipeline")
            
            # Create default pipeline config if not exists
            if not pipeline_config:
                print_info("Creating default pipeline configuration")
                raw_data_paths = [os.path.join(config.data_dir, "sample_train.jsonl")]
                processed_data_path = os.path.join(config.data_dir, "processed", "train_processed.jsonl")
                pipeline_config = create_default_pipeline_config(
                    data_paths=raw_data_paths,
                    output_path=processed_data_path
                )
            
            # Run data pipeline
            data_result = run_data_pipeline(
                config_dict=pipeline_config,
                data_dir=config.data_dir,
                output_dir=config.output_dir,
                verbose=verbose
            )
            
            results['data_processing'] = data_result
            processed_data_path = data_result.get('output_path', processed_data_path)
            
            if not data_result.get('success'):
                raise RuntimeError("Data processing pipeline failed")
            
            print_success("Data processing completed")
        
        # =====================================================================
        # STEP 3: Verify Processed Data
        # =====================================================================
        print_step(3, 5, "Verifying Processed Data")
        
        if not processed_data_path:
            # Try to determine from training config
            processed_data_path = train_config.get('train_data_path')
        
        if not processed_data_path:
            processed_data_path = os.path.join(config.data_dir, "processed", "train_processed.jsonl")
        
        if not verify_processed_data(processed_data_path, verbose=verbose):
            raise FileNotFoundError(f"Cannot verify processed data at: {processed_data_path}")
        
        # Update training config with data path
        train_config['train_data_path'] = processed_data_path
        
        print_success("Data verification passed")
        
        # =====================================================================
        # STEP 4: Launch Fine-tuning
        # =====================================================================
        if config.skip_training:
            print_step(4, 5, "Skipping Model Training (as requested)")
            results['training'] = {
                'success': True,
                'skipped': True
            }
            
        else:
            print_step(4, 5, "Launching Model Fine-tuning")
            print_info(f"Model: {train_config.get('model_name', 'Qwen/Qwen3-0.6B')}")
            print_info(f"Training data: {processed_data_path}")
            print_info(f"Output directory: {config.output_dir}")
            
            # Run fine-tuning
            training_result = run_fine_tuning(
                config_dict=train_config,
                output_dir=config.output_dir,
                verbose=verbose
            )
            
            results['training'] = training_result
            
            if not training_result.get('success'):
                raise RuntimeError("Model fine-tuning failed")
            
            print_success("Model fine-tuning completed")
            
            # Verify model output
            model_path = training_result.get('model_path')
            if model_path:
                verify_model_output(model_path)
        
        # =====================================================================
        # STEP 5: Report Results
        # =====================================================================
        print_step(5, 5, "Generating Final Report")
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        results['end_time'] = end_time.isoformat()
        results['duration_seconds'] = duration
        results['success'] = True
        
        # Save full results
        results_path = os.path.join(config.output_dir, "pipeline_results.json")
        os.makedirs(config.output_dir, exist_ok=True)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)
        
        print_success(f"Results saved to: {results_path}")
        
    except Exception as e:
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        results['end_time'] = end_time.isoformat()
        results['duration_seconds'] = duration
        results['success'] = False
        results['error'] = str(e)
        results['traceback'] = traceback.format_exc()
        
        if verbose:
            print_error(f"Pipeline failed: {e}")
            print("\nTraceback:")
            print(traceback.format_exc())
        
        raise
    
    return results


def print_final_summary(results: Dict[str, Any]):
    """Print the final execution summary."""
    print_header("Pipeline Execution Summary")
    
    print(f"\nStatus: {'✓ SUCCESS' if results['success'] else '✗ FAILED'}")
    print(f"Total Duration: {results['duration_seconds']:.2f} seconds")
    
    # Data processing summary
    if results.get('data_processing'):
        dp = results['data_processing']
        print_section("Data Processing")
        if dp.get('skipped'):
            print("  Status: SKIPPED (used existing data)")
        else:
            print(f"  Status: {'✓ SUCCESS' if dp.get('success') else '✗ FAILED'}")
        if dp.get('output_path'):
            print(f"  Output: {dp['output_path']}")
        if dp.get('output_verified'):
            print("  Verification: PASSED")
    
    # Training summary
    if results.get('training'):
        tr = results['training']
        print_section("Model Training")
        if tr.get('skipped'):
            print("  Status: SKIPPED")
        else:
            print(f"  Status: {'✓ SUCCESS' if tr.get('success') else '✗ FAILED'}")
        if tr.get('model_path'):
            print(f"  Model saved to: {tr['model_path']}")
        if tr.get('results', {}).get('train_loss'):
            print(f"  Final loss: {tr['results']['train_loss']:.4f}")
    
    if results.get('error'):
        print_section("Error Details")
        print(f"  {results['error']}")
    
    print("\n" + "=" * 70)


def main():
    """Main entry point for the script."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    verbose = args.verbose and not args.quiet
    
    # Print welcome message
    if verbose:
        print_header("AscendDataForge LLM Fine-tuning Pipeline")
        print("\nThis script orchestrates the complete workflow:")
        print("  1. Data Processing (AscendDataForge)")
        print("  2. Model Fine-tuning (Qwen3 with LoRA)")
        print()
    
    # Create pipeline configuration
    config = PipelineConfig(
        pipeline_config_path=args.pipeline_config,
        train_config_path=args.train_config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        skip_data_processing=args.skip_data_processing,
        skip_training=args.skip_training
    )
    
    try:
        # Run the pipeline
        results = run_full_pipeline(config, verbose=verbose)
        
        # Print final summary
        if verbose:
            print_final_summary(results)
        
        # Exit with appropriate code
        sys.exit(0 if results['success'] else 1)
        
    except Exception as e:
        if verbose:
            print_header("Pipeline Execution Failed")
            print(f"\nError: {e}")
            print("\nUse --help for usage information")
        sys.exit(1)


if __name__ == "__main__":
    main()

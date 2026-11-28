#!/usr/bin/env python3
"""
Data Pipeline Runner for AscendDataForge

This script executes data processing pipelines using AscendDataForge's skill system.
It supports loading pipeline configurations from YAML files, executing pipelines,
and saving execution reports to JSON.

Usage:
    python run_data_pipeline.py --config config/data_pipeline.yaml --output reports/pipeline_report.json
"""

import sys
import os
import argparse
import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

# Add AscendDataForge to path
sys.path.insert(0, '/mnt/e/Nodel/ExerciseProject/mindsdk-referenceapps/AscendDataForge')

from skills.skill_handlers.execution import execute_pipeline
from skills.skill_handlers.analysis import get_tracking_report
from skills.skill_handlers.discovery import list_operations, describe_operation
from skills.skill_handlers.construction import validate_pipeline_config


def load_pipeline_config(yaml_path: str) -> Dict[str, Any]:
    """
    Load and parse YAML pipeline configuration file.
    
    Args:
        yaml_path: Path to the YAML configuration file
        
    Returns:
        Dictionary containing the parsed pipeline configuration
        
    Raises:
        FileNotFoundError: If the YAML file doesn't exist
        yaml.YAMLError: If the YAML file is malformed
        ValueError: If the configuration structure is invalid
    """
    yaml_file = Path(yaml_path)
    
    if not yaml_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    
    if not yaml_file.is_file():
        raise ValueError(f"Path is not a file: {yaml_path}")
    
    print(f"📄 Loading pipeline configuration from: {yaml_path}")
    
    try:
        with open(yaml_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Failed to parse YAML file: {e}")
    
    if config is None:
        raise ValueError("Configuration file is empty")
    
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary")
    
    # Validate basic structure
    if 'pipeline' not in config:
        raise ValueError("Configuration missing required 'pipeline' key")
    
    pipeline_section = config['pipeline']
    if not isinstance(pipeline_section, dict):
        raise ValueError("'pipeline' must be a dictionary")
    
    if 'operations' not in pipeline_section:
        raise ValueError("Configuration missing required 'pipeline.operations' key")
    
    operations = pipeline_section['operations']
    if not isinstance(operations, list):
        raise ValueError("'pipeline.operations' must be a list")
    
    print(f"✅ Loaded configuration with {len(operations)} operations")
    
    return config


def validate_config(config: Dict[str, Any], verbose: bool = True) -> bool:
    """
    Validate pipeline configuration before execution.
    
    Args:
        config: Pipeline configuration dictionary
        verbose: Whether to print validation details
        
    Returns:
        True if configuration is valid, False otherwise
    """
    if verbose:
        print("🔍 Validating pipeline configuration...")
    
    validation_result = validate_pipeline_config(config)
    
    if verbose:
        print(f"   {validation_result['summary']}")
        
        if validation_result['errors']:
            print("   Errors:")
            for error in validation_result['errors']:
                print(f"     ❌ {error}")
        
        if validation_result['warnings']:
            print("   Warnings:")
            for warning in validation_result['warnings']:
                print(f"     ⚠️  {warning}")
    
    return validation_result['valid']


def run_pipeline(config_path: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Execute a data processing pipeline using the provided configuration.
    
    Args:
        config_path: Path to the YAML configuration file
        session_id: Optional session ID for tracking (auto-generated if not provided)
        
    Returns:
        Dictionary containing the execution results and metadata
        
    Raises:
        FileNotFoundError: If the configuration file doesn't exist
        ValueError: If the configuration is invalid
        RuntimeError: If pipeline execution fails
    """
    # Load configuration
    config = load_pipeline_config(config_path)
    
    # Validate configuration before execution
    if not validate_config(config, verbose=True):
        raise ValueError("Pipeline configuration validation failed. Please fix the errors above.")
    
    # Get operations count for progress reporting
    operations_count = len(config['pipeline']['operations'])
    print(f"\n🚀 Executing pipeline with {operations_count} operations...")
    print("=" * 60)
    
    # Execute the pipeline
    try:
        result = execute_pipeline(config, session_id=session_id)
    except Exception as e:
        raise RuntimeError(f"Pipeline execution failed: {str(e)}")
    
    # Print execution summary
    print("\n" + "=" * 60)
    print("📊 Execution Summary")
    print("=" * 60)
    print(f"   Session ID:        {result['session_id']}")
    print(f"   Status:            {'✅ SUCCESS' if result['status'] == 'success' else '❌ ERROR'}")
    print(f"   Start Time:        {result['start_time']}")
    print(f"   End Time:          {result['end_time']}")
    print(f"   Duration:          {result['duration_seconds']:.3f} seconds")
    print(f"   Operations Total:  {result['operations_total']}")
    print(f"   Operations Executed: {result['operations_executed']}")
    
    if result['input_records'] is not None:
        print(f"   Input Records:     {result['input_records']}")
    
    if result['output_records'] is not None:
        print(f"   Output Records:    {result['output_records']}")
    
    if result['output_columns']:
        print(f"   Output Columns:    {', '.join(result['output_columns'])}")
    
    # Print operation details
    if result['operations_summary']:
        print("\n📋 Operation Details:")
        for op in result['operations_summary']:
            status_icon = "✅" if op.get('success', True) else "❌"
            print(f"   {status_icon} [{op['index']}/{result['operations_total']}] {op['name']}")
            print(f"      Type: {op['type']}")
            if op.get('rows_in') is not None:
                print(f"      Rows In: {op['rows_in']}")
            if op.get('rows_out') is not None:
                print(f"      Rows Out: {op['rows_out']}")
            if op.get('rows_removed', 0) > 0:
                print(f"      Rows Removed: {op['rows_removed']}")
            if op.get('rows_added', 0) > 0:
                print(f"      Rows Added: {op['rows_added']}")
            if op.get('columns_added'):
                print(f"      Columns Added: {', '.join(op['columns_added'])}")
            if op.get('columns_removed'):
                print(f"      Columns Removed: {', '.join(op['columns_removed'])}")
            if op.get('error_message'):
                print(f"      Error: {op['error_message']}")
    
    # Print error message if execution failed
    if result['error_message']:
        print(f"\n❌ Error Message: {result['error_message']}")
    
    # Print note if available
    if result.get('note'):
        print(f"\n💡 Note: {result['note']}")
    
    return result


def save_report(report: Dict[str, Any], output_path: str) -> None:
    """
    Save the execution report to a JSON file.
    
    Args:
        report: Execution report dictionary
        output_path: Path where the JSON report will be saved
        
    Raises:
        IOError: If the report cannot be written to the specified path
        ValueError: If the report is not a valid dictionary
    """
    if not isinstance(report, dict):
        raise ValueError("Report must be a dictionary")
    
    output_file = Path(output_path)
    
    # Create parent directories if they don't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving execution report to: {output_path}")
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print(f"✅ Report saved successfully")
    except IOError as e:
        raise IOError(f"Failed to save report: {e}")


def list_available_operations(category: Optional[str] = None) -> None:
    """
    List all available operations in the AscendDataForge system.
    
    Args:
        category: Optional category filter for operations
    """
    print(f"🔍 Listing available operations{' (category: ' + category + ')' if category else ''}...")
    
    result = list_operations(category=category)
    
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
        if 'valid_categories' in result:
            print(f"   Valid categories: {', '.join(result['valid_categories'])}")
        return
    
    print(f"\n📚 Total Operations: {result['total']}")
    print(f"   Implemented: {result['implemented_count']}")
    if result.get('stub_count'):
        print(f"   Stubs (not implemented): {result['stub_count']}")
    if result.get('special_count'):
        print(f"   Special (requires Python API): {result['special_count']}")
    
    if result['categories'] and not category:
        print(f"\n📁 Available Categories: {', '.join(result['categories'])}")
    
    print("\n📝 Operations:")
    for op in result['operations']:
        status_icon = {
            'implemented': '✅',
            'stub': '📝',
            'special': '⚙️'
        }.get(op['status'], '❓')
        print(f"   {status_icon} {op['name']} ({op['category']}) - {op['description']}")
    
    if result.get('note'):
        print(f"\n💡 Note: {result['note']}")


def describe_op(operation_name: str) -> None:
    """
    Display detailed information about a specific operation.
    
    Args:
        operation_name: Name of the operation to describe
    """
    print(f"🔍 Describing operation: {operation_name}")
    
    result = describe_operation(operation_name)
    
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
        if 'suggestion' in result:
            print(f"   {result['suggestion']}")
        return
    
    print(f"\n📋 Operation: {result['name']}")
    print(f"   Category: {result['category']}")
    print(f"   Status: {result['status']}")
    print(f"   Description: {result['description']}")
    
    if result.get('params'):
        print(f"\n🔧 Parameters:")
        for param_name, param_spec in result['params'].items():
            required = "✅ Required" if param_spec.get('required') else "❌ Optional"
            param_type = param_spec.get('type', 'any')
            description = param_spec.get('description', 'No description')
            
            print(f"   • {param_name}")
            print(f"     Type: {param_type}")
            print(f"     Required: {required}")
            if 'default' in param_spec:
                print(f"     Default: {param_spec['default']}")
            if 'enum' in param_spec:
                print(f"     Allowed Values: {', '.join(map(str, param_spec['enum']))}")
            print(f"     Description: {description}")
    
    if result.get('required_params'):
        print(f"\n📌 Required Parameters: {', '.join(result['required_params'])}")
    
    if result.get('optional_params'):
        print(f"📎 Optional Parameters: {', '.join(result['optional_params'])}")
    
    if result.get('example'):
        print(f"\n📝 Example Configuration:")
        example_json = json.dumps(result['example'], indent=4, ensure_ascii=False)
        for line in example_json.split('\n'):
            print(f"   {line}")
    
    if result.get('usage_hint'):
        print(f"\n💡 Usage Hint: {result['usage_hint']}")


def main():
    """
    CLI entry point for the data pipeline runner.
    
    Supports the following commands:
    - run: Execute a pipeline from a YAML configuration file
    - list: List all available operations
    - describe: Get detailed information about a specific operation
    """
    parser = argparse.ArgumentParser(
        description='AscendDataForge Data Pipeline Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run a pipeline
  python run_data_pipeline.py run --config config/pipeline.yaml --output report.json
  
  # List all available operations
  python run_data_pipeline.py list
  
  # List operations in a specific category
  python run_data_pipeline.py list --category loading
  
  # Describe a specific operation
  python run_data_pipeline.py describe --name multimodal_loading
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Execute a data pipeline')
    run_parser.add_argument(
        '--config', '-c',
        type=str,
        required=True,
        help='Path to the YAML pipeline configuration file'
    )
    run_parser.add_argument(
        '--output', '-o',
        type=str,
        default='pipeline_report.json',
        help='Path to save the execution report JSON (default: pipeline_report.json)'
    )
    run_parser.add_argument(
        '--session-id', '-s',
        type=str,
        default=None,
        help='Optional session ID for tracking'
    )
    
    # List command
    list_parser = subparsers.add_parser('list', help='List available operations')
    list_parser.add_argument(
        '--category',
        type=str,
        default=None,
        help='Filter operations by category (e.g., loading, saving, cleaning)'
    )
    
    # Describe command
    describe_parser = subparsers.add_parser('describe', help='Describe a specific operation')
    describe_parser.add_argument(
        '--name', '-n',
        type=str,
        required=True,
        help='Name of the operation to describe'
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    try:
        if args.command == 'run':
            # Execute the pipeline
            result = run_pipeline(args.config, session_id=args.session_id)
            
            # Save the report
            save_report(result, args.output)
            
            # Exit with appropriate code
            if result['status'] == 'error':
                sys.exit(1)
            
        elif args.command == 'list':
            list_available_operations(category=args.category)
            
        elif args.command == 'describe':
            describe_op(args.name)
            
    except FileNotFoundError as e:
        print(f"❌ File Error: {e}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ YAML Error: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"❌ Configuration Error: {e}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"❌ Runtime Error: {e}")
        sys.exit(1)
    except IOError as e:
        print(f"❌ I/O Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

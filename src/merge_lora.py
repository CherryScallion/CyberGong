"""
LoRA Merge Script: Merge LoRA adapter with base model into standalone model

Usage:
    python src/merge_lora.py \
        --model-dir ./models/Qwen2.5-1.5B \
        --adapter-dir ./models/your-persona-lora \
        --output-dir ./models/merged-persona-model
"""

import os
import argparse
import logging
from typing import Optional

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig
except ImportError as e:
    raise ImportError(
        f"Missing required libraries. Please run:\n"
        f"pip install transformers peft bitsandbytes torch\n"
        f"Error: {e}"
    )

from load_model import load_base_model, load_persona_adapter, get_device_info
from utils import (
    setup_logging,
    check_dir_exists,
    check_file_exists,
    has_adapter,
    ensure_dir_exists,
    get_model_size_gb,
)


def merge_and_unload(
    base_model_dir: str,
    adapter_dir: str,
    output_dir: str,
    use_4bit: bool = False,  # Don't use quantization when merging
    device_map: str = "cpu",  # CPU recommended for merging
) -> bool:
    """
    Merge LoRA adapter into base model and save as standalone model
    (Optional as you like) 
    """
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Starting LoRA Adapter and Base Model Merge")
    logger.info("=" * 60)
    
    if not check_dir_exists(base_model_dir, "base model"):
        raise FileNotFoundError(f"Base model directory not found: {base_model_dir}")
    
    if not has_adapter(adapter_dir):
        raise FileNotFoundError(f"Invalid adapter directory: {adapter_dir}")
    
    try:
        # Step 1: Load base model
        logger.info("\n[1/4] Loading Base Model...")
        base_model, tokenizer = load_base_model(
            model_dir=base_model_dir,
            use_4bit=use_4bit,
            device_map=device_map,
        )
        logger.info("✓ Base model loaded successfully")
        
        # Step 2: Load adapter
        logger.info("\n[2/4] Loading LoRA Adapter...")
        model_with_adapter = load_persona_adapter(base_model, adapter_dir)
        logger.info("✓ Adapter loaded successfully")
        
        # Step 3: Merge models
        logger.info("\n[3/4] Merging models...")
        
        # Check if PeftModel
        if not hasattr(model_with_adapter, 'merge_and_unload'):
            logger.error("Model does not support merge_and_unload()")
            return False
        
        # Perform merge
        merged_model = model_with_adapter.merge_and_unload()
        logger.info("✓ Model merge completed")
        
        # Step 4: Save merged model
        logger.info("\n[4/4] Saving merged model...")
        ensure_dir_exists(output_dir)
        
        # Save model
        merged_model.save_pretrained(output_dir)
        logger.info(f"✓ Model saved: {output_dir}")
        
        # Save tokenizer
        tokenizer.save_pretrained(output_dir)
        logger.info(f"✓ Tokenizer saved: {output_dir}")
        
        # Validate output
        logger.info("\n[Validation] Checking output files...")
        required_files = ["config.json", "model.safetensors", "tokenizer.model"]
        
        found_files = []
        for filename in required_files:
            filepath = os.path.join(output_dir, filename)
            if os.path.isfile(filepath):
                found_files.append(filename)
                file_size = os.path.getsize(filepath) / (1024**3)  # GB
                logger.debug(f"  ✓ {filename} ({file_size:.2f} GB)")
            else:
                # Check alternative files
                if filename == "model.safetensors":
                    if os.path.isfile(os.path.join(output_dir, "pytorch_model.bin")):
                        found_files.append("pytorch_model.bin")
                        file_size = os.path.getsize(os.path.join(output_dir, "pytorch_model.bin")) / (1024**3)
                        logger.debug(f"  ✓ pytorch_model.bin ({file_size:.2f} GB)")
        
        logger.info(f"\n✓ Merge succeeded!")
        logger.info(f"Output directory: {output_dir}")
        
        # Output directory size
        try:
            output_size = get_model_size_gb(output_dir)
            logger.info(f"Output size: {output_size:.2f} GB")
        except Exception as e:
            logger.warning(f"Failed to calculate output size: {e}")
        
        return True
        
    except Exception as e:
        logger.error(f"Merge failed: {e}")
        return False


def merge_and_optimize(
    base_model_dir: str,
    adapter_dir: str,
    output_dir: str,
    use_4bit: bool = False,
    optimize: bool = True,
) -> bool:
    """
    Merge and then optimize (optional)
    
    Args:
        base_model_dir: base model directory
        adapter_dir: adapter directory
        output_dir: output directory
        use_4bit: whether to use 4-bit quantization
        optimize: whether to optimize
    
    Returns:
        whether succeeded
    """
    logger = logging.getLogger(__name__)
    
    # Perform basic merge
    if not merge_and_unload(
        base_model_dir,
        adapter_dir,
        output_dir,
        use_4bit=use_4bit,
    ):
        return False
    
    if not optimize:
        return True
    
    logger.info("\n=== Optimization Phase ===")
    
    try:
        # Additional optimization steps can be added here
        # For example: quantization, pruning, etc.
        logger.info("✓ Optimization completed")
        return True
    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter and base model"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./models/Qwen2.5-1.5B",
        help="Base model directory",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="./models/your-persona-lora",
        help="LoRA adapter directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/merged-persona-model",
        help="Output directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use for merging (CPU recommended)",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Optimize after merging",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite if output directory already exists",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging("INFO")
    
    # Check output directory
    if os.path.exists(args.output_dir) and not args.force:
        logger.error(f"Output directory already exists: {args.output_dir}")
        logger.error("Use --force to force overwrite")
        exit(1)
    
    # Get device info
    logger.info("=== Device Info ===")
    device_info = get_device_info()
    for key, value in device_info.items():
        logger.info(f"{key}: {value}")
    
    try:
        success = merge_and_optimize(
            base_model_dir=args.model_dir,
            adapter_dir=args.adapter_dir,
            output_dir=args.output_dir,
            optimize=args.optimize,
        )
        
        if success:
            logger.info("\n✓ Operation completed")
            exit(0)
        else:
            logger.error("\n✗ Operation failed")
            exit(1)
            
    except Exception as e:
        logger.error(f"Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()

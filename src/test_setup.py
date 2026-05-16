"""
Test script: Verify environment configuration and model loading capability

Usage:
    python test_setup.py                    # Complete test
    python test_setup.py --quick            # Quick test
    python test_setup.py --check-imports    # Check imports only
"""

import sys
import argparse
import logging

from utils import setup_logging

logger = setup_logging("INFO")


def check_python_version():
    """Check Python version"""
    logger.info("\n=== Checking Python Version ===")
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    logger.info(f"✓ Python {version}")
    
    if sys.version_info < (3, 9):
        logger.error("✗ Python version too low, requires 3.9+")
        return False
    return True


def check_imports():
    """Check if required libraries are installed"""
    logger.info("\n=== Checking Library Imports ===")
    
    required_modules = {
        "torch": "PyTorch",
        "transformers": "Transformers",
        "peft": "PEFT",
        "bitsandbytes": "BitsAndBytes",
        "yaml": "PyYAML",
        "huggingface_hub": "HuggingFace Hub",
    }
    
    all_ok = True
    for module, name in required_modules.items():
        try:
            __import__(module)
            logger.info(f"✓ {name} installed")
        except ImportError:
            logger.error(f"✗ {name} not installed")
            all_ok = False
    
    return all_ok


def check_cuda():
    """Check CUDA availability"""
    logger.info("\n=== Checking CUDA Support ===")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            logger.info(f"✓ CUDA available")
            logger.info(f"  - Device count: {torch.cuda.device_count()}")
            logger.info(f"  - Current device: {torch.cuda.current_device()}")
            logger.info(f"  - Device name: {torch.cuda.get_device_name(0)}")
            
            props = torch.cuda.get_device_properties(0)
            total_memory = props.total_memory / 1024**3
            logger.info(f"  - VRAM: {total_memory:.2f} GB")
            
            # Check if sufficient
            if total_memory < 2:
                logger.warning(f"✗ Insufficient VRAM (need 6GB+)")
                return False
            elif total_memory < 6:
                logger.warning(f"⚠ Small VRAM, please use 4-bit quantization")
            
            return True
        else:
            logger.warning("⚠ CUDA not available, will use CPU (inference will be slow)")
            return True  # Not an error, can use CPU
            
    except Exception as e:
        logger.warning(f"⚠ CUDA check failed: {e}")
        return True


def check_config():
    """Check config file"""
    logger.info("\n=== Checking Config File ===")
    
    try:
        from utils import load_config
        config = load_config("./configs/infer.yaml")
        logger.info("✓ Config file valid")
        logger.debug(f"  - Base model: {config['model']['base_model_dir']}")
        logger.debug(f"  - Adapter: {config['model'].get('adapter_dir', 'N/A')}")
        return True
    except Exception as e:
        logger.error(f"✗ Config file error: {e}")
        return False


def check_directories():
    """Check project directory structure"""
    logger.info("\n=== Checking Directory Structure ===")
    
    import os
    
    required_dirs = [
        "configs",
        "src",
        "data",
        "models",
    ]
    
    all_ok = True
    for dirname in required_dirs:
        if os.path.isdir(dirname):
            logger.info(f"✓ {dirname}/ exists")
        else:
            logger.error(f"✗ {dirname}/ not found")
            all_ok = False
    
    return all_ok


def check_model_files():
    """Check model files"""
    logger.info("\n=== Checking Model Files ===")
    
    import os
    from utils import get_model_size_gb
    
    base_model_dir = "./models/Qwen2.5-1.5B"
    
    if os.path.isdir(base_model_dir):
        try:
            size = get_model_size_gb(base_model_dir)
            if size > 0.1:
                logger.info(f"✓ Base model exists ({size:.2f} GB)")
                return True
            else:
                logger.warning(f"⚠ Base model directory is empty")
                return False
        except Exception as e:
            logger.warning(f"⚠ Unable to check base model: {e}")
            return False
    else:
        logger.warning(f"⚠ Base model missing")
        logger.info(f"  Run: python src/download_model.py")
        return False


def test_model_loading():
    """Test loading base model and adapter (if exists)"""
    logger.info("\n=== Testing Model Loading ===")
    
    import os
    from load_model import load_base_model, get_device_info
    
    base_model_dir = "./models/Qwen2.5-1.5B"
    
    if not os.path.isdir(base_model_dir):
        logger.warning(f"⚠ Base model missing, skipping loading test")
        return False
    
    try:
        logger.info("Loading model...")
        device_info = get_device_info()

        model, tokenizer = load_base_model(
            base_model_dir,
            use_4bit=True,
            device_map="auto",
        )
        
        logger.info("✓ Model loaded successfully")
        logger.info(f"  - Tokenizer vocab: {len(tokenizer)}")
        logger.info(f"  - Model type: {type(model).__name__}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Model loading failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="CyberGong Environment Test")
    parser.add_argument("--quick", action="store_true", help="quick test (skip model loading)")
    parser.add_argument("--check-imports", action="store_true", help="check library imports only")
    
    args = parser.parse_args()
    
    logger.info("\n" + "=" * 60)
    logger.info("CyberGong Environment Test")
    logger.info("=" * 60)
    
    results = {}
    
    results["Python version"] = check_python_version()
    results["Library imports"] = check_imports()
    
    if args.check_imports:
        logger.info("\n✓ Library imports check completed")
        return all(results.values())
    
    results["CUDA support"] = check_cuda()
    results["Config files"] = check_config()
    results["Directory structure"] = check_directories()
    results["Model files"] = check_model_files()
    
    if not args.quick:
        logger.warning("\n⚠ Full test includes model loading, which may take a long time...")
        if results["Model files"]:
            results["Model loading"] = test_model_loading()
    
    # 总结
    logger.info("\n" + "=" * 60)
    logger.info("summary")
    logger.info("=" * 60)
    
    for name, result in results.items():
        status = "✓" if result else "✗"
        logger.info(f"{status} {name}")
    
    all_ok = all(results.values())
    
    if all_ok:
        logger.info("\n✓ All checks passed, environment configuration is complete!")
        return 0
    else:
        logger.error("\n✗ There are failed checks, please fix them as indicated above")
        return 1


if __name__ == "__main__":
    exit(main())

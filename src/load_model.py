"""
Model loading script: Support local loading, 4-bit quantization, LoRA adapter mounting

Core features:
    - Load base model from local directory
    - Support 4-bit / 8-bit quantization
    - Auto-mount LoRA adapter
    - Automatic device allocation
"""

import os
import logging
from typing import Tuple, Optional, Dict, Any

try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )
    from peft import PeftModel, PeftConfig
except ImportError as e:
    raise ImportError(
        "Missing required libraries. Please run:\n"
        "pip install transformers peft bitsandbytes torch\n"
        f"Error: {e}"
    )

from utils import (
    setup_logging,
    check_dir_exists,
    has_adapter,
    validate_model_structure,
    get_model_size_gb,
)


def get_quantization_config(use_4bit: bool = True, use_8bit: bool = False) -> Optional[BitsAndBytesConfig]:
    """
    Get quantization config.
    RTX 3060 6GB prefers 4-bit.
    """
    if use_4bit:
        logging.getLogger(__name__).info("Enable 4-bit quantization")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    if use_8bit:
        logging.getLogger(__name__).info("Enable 8-bit quantization")
        return BitsAndBytesConfig(
            load_in_8bit=True,
        )

    return None


def load_base_model(
    model_dir: str,
    use_4bit: bool = True,
    use_8bit: bool = False,
    device_map: str | Dict[str, int] = "auto",
    trust_remote_code: bool = True,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load base model from local directory.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Start loading base model: {model_dir}")

    if not check_dir_exists(model_dir, "base model"):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    if not validate_model_structure(model_dir):
        raise ValueError(f"Model directory structure incomplete: {model_dir}")

    try:
        model_size = get_model_size_gb(model_dir)
        logger.info(f"Model directory size: {model_size:.2f} GB")
    except Exception as e:
        logger.warning(f"Failed to calculate model size: {e}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            trust_remote_code=trust_remote_code,
            use_fast=True,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        quantization_config = get_quantization_config(use_4bit=use_4bit, use_8bit=use_8bit)

        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )

        model.config.use_cache = False

        logger.info(f"Model loaded successfully: {type(model).__name__}")
        return model, tokenizer

    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        raise


def load_persona_adapter(
    base_model: AutoModelForCausalLM,
    adapter_dir: str,
) -> AutoModelForCausalLM:
    """
    Load LoRA adapter and mount it to base model.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Start loading LoRA adapter: {adapter_dir}")

    if not check_dir_exists(adapter_dir, "adapter"):
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    if not has_adapter(adapter_dir):
        raise FileNotFoundError(
            "Missing required adapter files, need at least: "
            "adapter_config.json + adapter_model.safetensors or adapter_model.bin"
        )

    try:
        model_with_adapter = PeftModel.from_pretrained(
            base_model,
            adapter_dir,
            is_trainable=False,
        )

        logger.info("Adapter loaded successfully")

        try:
            adapter_config = PeftConfig.from_pretrained(adapter_dir)
            logger.debug(f"Adapter config: {adapter_config}")
        except Exception as e:
            logger.warning(f"Unable to read adapter config: {e}")

        return model_with_adapter

    except Exception as e:
        logger.error(f"Adapter loading failed: {e}")
        raise


def load_model_for_inference(
    base_model_dir: str,
    adapter_dir: Optional[str] = None,
    use_4bit: bool = True,
    use_8bit: bool = False,
    device_map: str | Dict[str, int] = "auto",
    trust_remote_code: bool = True,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load base model + optional adapter in one step.
    """
    model, tokenizer = load_base_model(
        model_dir=base_model_dir,
        use_4bit=use_4bit,
        use_8bit=use_8bit,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )

    if adapter_dir:
        model = load_persona_adapter(model, adapter_dir)

    model.eval()
    return model, tokenizer


def merge_persona_adapter(
    base_model_dir: str,
    adapter_dir: str,
    output_dir: str,
    use_4bit: bool = True,
    use_8bit: bool = False,
    device_map: str | Dict[str, int] = "auto",
    trust_remote_code: bool = True,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Merge base model + adapter into a standalone model and save.
    """
    logger = logging.getLogger(__name__)
    model, tokenizer = load_model_for_inference(
        base_model_dir=base_model_dir,
        adapter_dir=adapter_dir,
        use_4bit=use_4bit,
        use_8bit=use_8bit,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )

    if not isinstance(model, PeftModel):
        raise TypeError("Current model is not a PeftModel, cannot merge adapter")

    merged_model = model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    logger.info(f"Merged model saved to: {output_dir}")
    return merged_model, tokenizer


def get_device_info() -> Dict[str, Any]:
    """
    Get device information.
    """
    device_info = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
    }

    if torch.cuda.is_available():
        device_info["device_name"] = torch.cuda.get_device_name(0)
        device_info["total_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        device_info["allocated_memory_gb"] = torch.cuda.memory_allocated(0) / 1024**3

    logging.getLogger(__name__).info(f"Device info: {device_info}")
    return device_info


def main():
    """
    Test loading process.
    """
    logger = setup_logging("INFO")

    base_model_dir = "./models/Qwen2.5-1.5B"
    adapter_dir = "./models/your-persona-lora"

    try:
        get_device_info()

        logger.info("=== Loading Base Model ===")
        model, tokenizer = load_base_model(base_model_dir, use_4bit=True)

        logger.info(f"Tokenizer vocab size: {len(tokenizer)}")

        if has_adapter(adapter_dir):
            logger.info("=== Loading LoRA Adapter ===")
            model = load_persona_adapter(model, adapter_dir)
            logger.info("Adapter mounted successfully")
        else:
            logger.warning(f"Adapter not found: {adapter_dir}")

        logger.info("Loading test completed")

    except Exception as e:
        logger.error(f"Error: {e}")


if __name__ == "__main__":
    main()
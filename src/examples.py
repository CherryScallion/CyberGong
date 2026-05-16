import os
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_basic_inference():
    logger.info("\n" + "=" * 60)
    logger.info("Basic inference")
    logger.info("=" * 60)
    
    from load_model import load_base_model
    from chat import PersonaChat
    
    model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
    chat = PersonaChat(model, tokenizer)
    
    prompts = [
        "Hello, please introduce yourself",
        "What is machine learning?",
    ]
    
    for prompt in prompts:
        response = chat.generate(prompt)
        logger.info(f"Q: {prompt}")
        logger.info(f"A: {response}\n")


# ============================================================================
# LoRA Adapter
# ============================================================================

def example_with_adapter():
    """LoRA Adapter example"""
    logger.info("\n" + "=" * 60)
    logger.info("LoRA Adapter Example")
    logger.info("=" * 60)
    
    import os
    from load_model import load_base_model, load_persona_adapter
    from chat import PersonaChat
    from utils import has_adapter
    
    base_model_dir = "./models/Qwen2.5-1.5B"
    adapter_dir = "./models/your-persona-lora"
    
    # Base model
    model, tokenizer = load_base_model(base_model_dir)
    
    # Adapter
    if has_adapter(adapter_dir):
        model = load_persona_adapter(model, adapter_dir)
        logger.info("✓ Adapter loaded")
    else:
        logger.warning(f"⚠ Adapter not found: {adapter_dir}")
    
    # Create chat instance
    config = {
        "generation": {
            "max_new_tokens": 256,
            "temperature": 0.8,
            "top_p": 0.95,
        }
    }
    chat = PersonaChat(model, tokenizer, config)
    
    # Infer
    response = chat.generate("Introduce an interesting programming concept in your unique style")
    logger.info(f"Response: {response}")



def example_batch_inference():
    """Batch inference example"""
    logger.info("\n" + "=" * 60)
    logger.info("Batch Inference")
    logger.info("=" * 60)
    
    import json
    from load_model import load_base_model
    from chat import PersonaChat
    

    logger.info("Loading model...")
    model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
    chat = PersonaChat(model, tokenizer)
    
    test_data = []
    if os.path.exists("./data/prompts.jsonl"):
        with open("./data/prompts.jsonl", "r", encoding="utf-8") as f:
            test_data = [json.loads(line) for line in f if line.strip()]
    
    if not test_data:
        test_data = [
            {"prompt": "Hello", "expected_style": "Friendly"},
            {"prompt": "1 + 1 = ?", "expected_style": "Concise"},
        ]
    
    results = []
    for item in test_data:
        prompt = item.get("prompt", "")
        response = chat.generate(prompt, update_history=False)
        
        result = {
            "prompt": prompt,
            "response": response,
            "expected_style": item.get("expected_style", ""),
        }
        results.append(result)
        
        logger.info(f"Q: {prompt}")
        logger.info(f"A: {response}\n")
    
    output_file = "batch_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"✓ Results saved: {output_file}")


# ============================================================================
# driven by config
# ============================================================================

def example_config_driven():
    logger.info("\n" + "=" * 60)
    logger.info("Config-driven example")
    logger.info("=" * 60)
    
    from utils import load_config
    from load_model import load_base_model
    from chat import PersonaChat
    
    config = load_config("./configs/infer.yaml")
    

    base_model_dir = config["model"]["base_model_dir"]
    use_4bit = config["quantization"]["use_4bit"]
    system_prompt = config["chat"]["system_prompt"]
    
    logger.info(f"Config:")
    logger.info(f"  - Base model: {base_model_dir}")
    logger.info(f"  - 4-bit: {use_4bit}")
    logger.info(f"  - System prompt: {system_prompt}")
    
    model, tokenizer = load_base_model(
        base_model_dir,
        use_4bit=use_4bit,
    )

    chat = PersonaChat(model, tokenizer, config)

    response = chat.generate("Infer based on config")
    logger.info(f"Response: {response}")


# ============================================================================
# self-defined inference loop
# ============================================================================

def example_custom_inference_loop():
    """Custom inference loop example"""
    logger.info("\n" + "=" * 60)
    logger.info("Custom Inference Loop")
    logger.info("=" * 60)
    
    import torch
    from load_model import load_base_model
    
    model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
    
    prompts = [
        "Write a Python function",
        "Explain Transformer",
    ]
    
    for prompt in prompts:
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=128,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        
        response = tokenizer.decode(
            outputs[0][inputs.shape[1]:],
            skip_special_tokens=True
        ).strip()
        
        logger.info(f"Q: {prompt}")
        logger.info(f"A: {response}\n")


# ============================================================================
# error handling
# ============================================================================

def example_error_handling():
    """error handling"""
    logger.info("\n" + "=" * 60)
    logger.info("error handling")
    logger.info("=" * 60)
    
    from load_model import load_base_model, load_persona_adapter
    from utils import check_dir_exists, has_adapter
    
    if not check_dir_exists("./models/Qwen2.5-1.5B", "base model"):
        logger.error("no model found, please check the path and try again.")
        return
    
    try:
        #base model
        model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
        
        adapter_dir = "./models/your-persona-lora"
        if has_adapter(adapter_dir):
            try:
                model = load_persona_adapter(model, adapter_dir)
                logger.info("✓ Adapter loaded successfully")
            except Exception as e:
                logger.warning(f"⚠ Adapter failed to load: {e}")
                logger.info("Continuing with base model")
        else:
            logger.info("Adapter not found, using base model only")

        logger.info("✓ complete inference setup")
        
    except Exception as e:
        logger.error(f"✗ error: {e}")


# ============================================================================
# main
# ============================================================================

def main():
    """run examples"""
    import argparse
    
    parser = argparse.ArgumentParser(description="run examples for CyberGong")
    parser.add_argument(
        "--example",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help="run example (1-6)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="run all examples",
    )
    
    args = parser.parse_args()
    
    examples = {
        1: example_basic_inference,
        2: example_with_adapter,
        3: example_batch_inference,
        4: example_config_driven,
        5: example_custom_inference_loop,
        6: example_error_handling,
    }
    
    if args.all:
        for example_func in examples.values():
            try:
                example_func()
            except Exception as e:
                logger.error(f"Error occurred while running example: {e}")
    elif args.example:
        try:
            examples[args.example]()
        except Exception as e:
            logger.error(f"Error occurred while running example {args.example}: {e}")
    else:
        logger.info("\nAvailable examples:")
        logger.info("  1. Basic Inference")
        logger.info("  2. Using LoRA Adapter")
        logger.info("  3. Batch Inference")
        logger.info("  4. Config-driven")
        logger.info("  5. Self-defined Inference Loop")
        logger.info("  6. Error Handling")
        logger.info("\nRun: python examples.py --example 1")


if __name__ == "__main__":
    main()

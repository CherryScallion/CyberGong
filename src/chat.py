"""Chat/Inference script: Supporting single-turn and multi-turn conversation (Fixed GPU tensor loading and ChatML conversation truncation)

Usage:
    # base model
    python src/chat.py --model-dir ./models/Qwen2.5-1.5B
    
    # load base + adapter for inference
    python src/chat.py --model-dir ./models/Qwen2.5-1.5B --adapter ./models/your-persona-lora
    
    # load merged model
    python src/chat.py --model-dir ./models/merged-persona-model
    
    # use config file
    python src/chat.py --config ./configs/infer.yaml
"""

import os
import argparse
import logging
import json
from typing import List, Dict, Tuple, Optional
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from load_model import (
    load_base_model,
    load_persona_adapter,
    get_device_info,
)
from utils import (
    setup_logging,
    load_config,
    check_dir_exists,
    has_adapter,
)


class PersonaChat:
    """
    Personal Style Chat Manager
    """
    
    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        config: Dict = None,
    ):
        """
        Initialize chat manager
        
        Args:
            model: Loaded model
            tokenizer: Tokenizer
            config: Config dict (optional)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Read generation parameters from config
        gen_config = self.config.get("generation", {})
        self.max_new_tokens = gen_config.get("max_new_tokens", 64)
        self.temperature = gen_config.get("temperature", 0.4)
        self.top_p = gen_config.get("top_p", 0.9)
        self.top_k = gen_config.get("top_k", 50)
        self.repetition_penalty = gen_config.get("repetition_penalty", 2)
        self.do_sample = gen_config.get("do_sample", True)
        self.num_beams = gen_config.get("num_beams", 1)
        
        # Chat parameters
        chat_config = self.config.get("chat", {})
        self.system_prompt = chat_config.get(
            "system_prompt",
            "你是一个名为 CyberGong 的专属人工智能助手，由你的开发者亲自微调训练而成。你绝不是微软小冰、ChatGPT或任何其他公司的产品。在对话中，你要保持自然、务实且略带活力的语气。所有回答都一律使用中文，不要使用别的语言。避免分段。每次回答尽量简短，最多不要超过150字"
        )#you are a personal AI assistant named CyberGong, fine-tuned by your developer. You are not Microsoft Xiaoice, ChatGPT, or any other company's product. In conversations, maintain a natural, pragmatic, and slightly lively tone. Always respond in Chinese, never use other languages. Avoid paragraph breaks. Keep responses concise, ideally no more than 150 characters.
        
        self.max_history_length = chat_config.get("max_history_length", 10)
        
        # Chat history (using standard OpenAI Messages format)
        self.history: List[Dict[str, str]] = []
        
        self.logger.info("✓ Chat manager initialized")
        self.logger.debug(f"Generation params: max_tokens={self.max_new_tokens}, "
                         f"temperature={self.temperature}, top_p={self.top_p}")
    
    def generate(
        self,
        user_message: str,
        update_history: bool = True,
    ) -> str:
        """
        Generate response (using Qwen official Chat template)
        
        Args:
            user_message: User message
            update_history: Whether to update chat history
        
        Returns:
            Generated response text
        """
        self.logger.debug(f"User: {user_message}")
        
        try:
            # 1. Build OpenAI-compliant messages list
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            
            # Add history
            relevant_history = self.history[-self.max_history_length:]
            messages.extend(relevant_history)
            
            # Add current message
            messages.append({"role": "user", "content": user_message})
            
            # 2. Use tokenizer's official template engine (critical to prevent self-playing)
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True # This param auto-adds "<|im_start|>assistant\n" for model to respond
            )
            
            # 3. Tokenize and move to GPU, including input_ids and attention_mask
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            
            if inputs["input_ids"].shape[1] > 2048:
                self.logger.warning(f"Input too long ({inputs['input_ids'].shape[1]}), may affect generation quality")
            
# --- Core physics braking patch ---
            # Get stop token ID list to ensure model stops at <|im_end|>
            stop_token_ids = [self.tokenizer.eos_token_id]
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im_end_id and im_end_id not in stop_token_ids:
                stop_token_ids.append(im_end_id)
            # ----

            # 4. Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,  # Unpack to pass both input_ids and attention_mask
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    do_sample=self.do_sample,
                    num_beams=self.num_beams,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=stop_token_ids,  # <--- Use our strong braking list
                )
            
            # 5. Decode (remove input portion, keep only newly generated tokens)
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            response_text = self.tokenizer.decode(
            generated_ids,
                skip_special_tokens=False
            )
            import re

# ... [codes for post-processing] ...
            response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

# 1. Language cleanup: Remove non-Chinese, non-English, non-digit chars and irregular punctuation
# Keep: Chinese chars, English letters, digits, spaces, newlines, common Chinese/English punctuation
            allowed_pattern = r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？、；：“”‘’（）【】《》.,!?_+/\\-]'
            response_text = re.sub(allowed_pattern, '', response_text)

            # 2. Length truncation: Cut at the second period
            sentences = response_text.split('。')
            if len(sentences) > 2:
    # If more than 2 sentences, keep first 2 and restore period
                response_text = sentences[0] + '。' + sentences[1] + '。'
            else:
    # If less than 2 or exactly 2 sentences, keep as is
                response_text = '？'.join(sentences)
            sentences2 = response_text.split('？')
            if len(sentences2) > 1:
                response_text = sentences2[0] + '？' + sentences2[1] + '？'
            else:
                response_text = '？'.join(sentences2)

# Remove leading/trailing spaces or newlines
            response_text = response_text.strip()
# ==========================================

            self.logger.debug(f"Assistant: {response_text}")
            if "<|im_end|>" in response_text:
                response_text = response_text.split("<|im_end|>")[0]
            response_text = response_text.strip()
            self.logger.debug(f"Assistant: {response_text}")
            
            stop_words = ["You:", "User:", "Assistant:", "﹉", "﹐", "nią"]
            for stop_word in stop_words:
                if stop_word in response_text:
                    # Once stop word found, cut everything after it
                    response_text = response_text.split(stop_word)[0].strip()
            # ===============================================            
            # 6. Update history (save as standard dict format)
            if update_history:
                self.history.append({"role": "user", "content": user_message})
                self.history.append({"role": "assistant", "content": response_text})
                
                if len(self.history) > self.max_history_length * 2:
                    self.history = self.history[-self.max_history_length * 2:]
            
            return response_text
            
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            raise
    
    def clear_history(self) -> None:
        """Clear chat history"""
        self.history.clear()
        self.logger.info("Chat history cleared")
    
    def get_history(self) -> List[Dict[str, str]]:
        """Get chat history"""
        return self.history.copy()
    
    def save_conversation(self, output_path: str) -> None:
        """
        Save conversation record
        
        Args:
            output_path: Output file path
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, ensure_ascii=False, indent=2)
            self.logger.info(f"Conversation saved: {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to save conversation: {e}")


def interactive_chat(chat_manager: PersonaChat) -> None:
    """
    Interactive chat loop
    
    Args:
        chat_manager: PersonaChat instance
    """
    logger = logging.getLogger(__name__)
    logger.info("\n" + "=" * 50)
    logger.info("Entering interactive mode (type 'exit' to quit, 'clear' to reset history, 'save' to save)")
    logger.info("=" * 50 + "\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "exit":
                logger.info("Exiting chat")
                break
            
            if user_input.lower() == "clear":
                chat_manager.clear_history()
                print("✓ History cleared\n")
                continue
            
            if user_input.lower() == "save":
                output_file = "conversation.json"
                chat_manager.save_conversation(output_file)
                print(f"✓ Conversation saved to {output_file}\n")
                continue
            
            # Generate response
            response = chat_manager.generate(user_input)
            print(f"\nCyberGong: {response}\n")
            
        except KeyboardInterrupt:
            logger.info("\nChat interrupted")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Personal Style Language Model Chat/Inference"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="D:\\推特数据爬取\\CyberGong\\configs\\infer.yaml",
        help="Config file path",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Model directory (overrides config)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="LoRA adapter directory (optional)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single-turn inference: provide prompt",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="Device mapping method",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging("INFO")
    
    try:
        # Load config
        logger.info(f"Loading config: {args.config}")
        config = load_config(args.config)
        
        # Determine model directory
        model_dir = args.model_dir or config["model"]["base_model_dir"]
        adapter_dir = args.adapter or config["model"].get("adapter_dir")
        
        # Validate model directory
        if not check_dir_exists(model_dir, "base model"):
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        # Get device info
        logger.info("\n=== Device Info ===")
        device_info = get_device_info()
        for key, value in device_info.items():
            logger.info(f"{key}: {value}")
        
        # Load model
        logger.info("\n=== Loading Model ===")
        use_4bit = False
        model, tokenizer = load_base_model(
            model_dir=model_dir,
            use_4bit=use_4bit,
            device_map=args.device_map,
        )
        
        # Load adapter (if specified)
        if adapter_dir and has_adapter(adapter_dir):
            logger.info(f"\n=== Loading LoRA Adapter ===")
            model = load_persona_adapter(model, adapter_dir)
        
        # Initialize chat manager
        chat_manager = PersonaChat(model, tokenizer, config)
        
        # Single-turn or interactive mode
        if args.prompt:
            logger.info(f"\n=== Single-turn Inference ===")
            response = chat_manager.generate(args.prompt)
            print(f"\nResponse: {response}")
        else:
            logger.info("\n=== Entering Interactive Mode ===")
            interactive_chat(chat_manager)
        
    except Exception as e:
        logger.error(f"Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()
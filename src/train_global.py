"""
QLoRA Training Script: Personal style fine-tuning for Qwen2.5-1.5B (Fixed data leakage and Loss Masking)

Usage:
    python src/train_global.py --config ./configs/train.yaml
    python src/train_global.py --model-dir ./models/Qwen2.5-1.5B --data-file ./data/training_dataset.jsonl
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import os
os.environ["USE_TF"] = "0"          # Absolutely prohibit loading TensorFlow
os.environ["USE_TORCH"] = "1"       # Force use of PyTorch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
import json
import logging
import sys
from typing import Dict, Any

model_dir = "D:\\推特数据爬取\\CyberGong\\models\\Qwen2.5-1.5B"
try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        BitsAndBytesConfig,
    )
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    # [Fix Import]: Import DataCollator dedicated for instruction fine-tuning
    from trl import DataCollatorForCompletionOnlyLM
except ImportError as e:
    raise ImportError(
        "Missing required libraries. Please run:\n"
        "pip install transformers torch peft bitsandbytes accelerate datasets pyyaml trl jinja2\n"
        f"Error: {e}"
    )

sys.path.append(os.path.dirname(__file__))

from utils import (
    setup_logging,
    load_config,
    check_file_exists,
    check_dir_exists,
    ensure_dir_exists,
)

# More stable defaults on 6GB VRAM
DEFAULT_MAX_LENGTH = 400


class TrainingDataset(Dataset):
    """
    Training dataset: Support multiple JSONL formats.
    Forcibly converted to strict ChatML template format, refuses silent failures.
    """

    def __init__(self, data_file: str, tokenizer: AutoTokenizer, max_length: int = DEFAULT_MAX_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []
        self.logger = logging.getLogger(__name__)

        self.logger.info(f"Loading training data: {data_file}")

        if not check_file_exists(data_file, "training data"):
            raise FileNotFoundError(f"Training data file not found: {data_file}")

        with open(data_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)
                    self.data.append(item)
                except json.JSONDecodeError as e:
                    self.logger.warning(f"JSON parsing error at line {line_num}: {e}")
                    continue

        self.logger.info(f"Successfully loaded {len(self.data)} training samples")

    def __len__(self):
        return len(self.data)

    def _item_to_text(self, item: Dict[str, Any]) -> str:
        # [Fix 1]: Force use of Qwen official Chat Template, remove silent failure mechanism
        if "messages" in item and isinstance(item["messages"], list):
            # If jinja2 library is missing, an exception is thrown directly instead of degrading to incorrect text concatenation
            return self.tokenizer.apply_chat_template(
                item["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )

        # Compatible with old format, also force apply ChatML special control tokens
        eos = self.tokenizer.eos_token or ""
        if "prompt" in item and "response" in item:
            return f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n{item['response']}<|im_end|>\n"

        if "input" in item and "output" in item:
            return f"<|im_start|>user\n{item['input']}<|im_end|>\n<|im_start|>assistant\n{item['output']}<|im_end|>\n"

        text = str(item)
        return text if text.endswith(eos) else text + eos

    def __getitem__(self, idx):
        item = self.data[idx]
        text = self._item_to_text(item)

        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
            return_tensors=None,
        )

        return tokenized


def print_trainable_parameters(model):
    trainable = 0
    total = 0
    for _, p in model.named_parameters():
        num = p.numel()
        total += num
        if p.requires_grad:
            trainable += num
    ratio = 100 * trainable / total if total > 0 else 0
    logging.getLogger(__name__).info(
        f"Trainable params: {trainable:,} || All params: {total:,} || Trainable%: {ratio:.4f}"
    )


def build_lora_config(config: Dict[str, Any]) -> LoraConfig:
    lora_cfg = config.get("lora", {})

    return LoraConfig(
        r=int(lora_cfg.get("r", 16)),  # Adjusted to value more suitable for identity fine-tuning
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=lora_cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )


def train_global_model(
    model_dir: str,
    data_file: str,
    output_dir: str,
    config: Dict[str, Any],
) -> bool:
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("Start QLoRA training")
    logger.info("=" * 60)

    try:
        # 1) tokenizer
        logger.info("[1/5] Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            trust_remote_code=True,
            use_fast=True,
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        # 2) model (4bit)
        logger.info("[2/5] Loading 4-bit base model...")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            quantization_config=quant_config,
        )
        model.config.use_cache = False

        # 3) prepare for kbit + LoRA
        logger.info("[3/5] Preparing QLoRA / LoRA...")
        model = prepare_model_for_kbit_training(model)
        
        lora_config = build_lora_config(config)
        model = get_peft_model(model, lora_config)

        # 4) dataset
        logger.info("[4/5] Preparing training dataset...")
        data_cfg = config.get("data", {})
        max_length = int(data_cfg.get("max_length", DEFAULT_MAX_LENGTH))
        train_dataset = TrainingDataset(
            data_file=data_file,
            tokenizer=tokenizer,
            max_length=max_length,
        )

        if len(train_dataset) == 0:
            raise ValueError("Training dataset is empty")

        # [Fix 2]: Use CompletionOnlyLM to mask Loss calculation for User prompt part
        response_template = "<|im_start|>assistant\n"
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=response_template,
            tokenizer=tokenizer,
        )

        # 5) training args
        logger.info("[5/5] Configuring training parameters and starting training...")
        train_cfg = config.get("training", {})

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=int(train_cfg.get("num_train_epochs", 4)),
            per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
            gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 16)),
            learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
            warmup_steps=int(train_cfg.get("warmup_steps", 50)),
            logging_steps=int(train_cfg.get("logging_steps", 10)),
            save_steps=int(train_cfg.get("save_steps", 100)),
            save_total_limit=int(train_cfg.get("save_total_limit", 2)),
            evaluation_strategy="no",
            save_strategy="steps",
            fp16=bool(train_cfg.get("fp16", True)),
            bf16=bool(train_cfg.get("bf16", False)),
            gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
            optim=train_cfg.get("optim", "adamw_torch"),
            lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
            report_to="none",
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            save_safetensors=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )

        trainer.train()

        logger.info("Saving LoRA adapter...")
        ensure_dir_exists(output_dir)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        logger.info(f"Training completed, output directory: {output_dir}")
        return True

    except Exception as e:
        logger.exception(f"Training failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="QLoRA training Qwen2.5-1.5B")
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/train.yaml",
        help="Training config file",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./models/Qwen2.5-1.5B",
        help="Base model directory",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="./data/training_dataset.jsonl",
        help="Training data file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/your-persona-lora",
        help="Output directory (LoRA adapter)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate",
    )

    args = parser.parse_args()

    logger = setup_logging("INFO")

    try:
        if os.path.exists(args.config):
            config = load_config(args.config)
        else:
            logger.warning(f"Config file not found, using default config: {args.config}")
            config = {}

        args.model_dir = "D:\\推特数据爬取\\CyberGong\\models\\Qwen2.5-1.5B"
        args.data_file = "D:/推特数据爬取/CyberGong/data/training_dataset.jsonl"
        args.output_dir = os.path.abspath(args.output_dir)

        if "training" not in config:
            config["training"] = {}
        config["training"]["learning_rate"] = args.learning_rate

        logger.info(
            f"Paths: model_dir={repr(args.model_dir)}, data_file={repr(args.data_file)}, output_dir={repr(args.output_dir)}"
        )

        if not check_dir_exists(args.model_dir, "model directory"):
            raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

        if not check_file_exists(args.data_file, "training data"):
            raise FileNotFoundError(f"Training data file not found: {args.data_file}")

        success = train_global_model(
            model_dir=args.model_dir,
            data_file=args.data_file,
            output_dir=args.output_dir,
            config=config,
        )

        if success:
            logger.info("Training completed")
            raise SystemExit(0)
        else:
            logger.error("Training failed")
            raise SystemExit(1)

    except Exception as e:
        logger.exception(f"Error: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
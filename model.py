"""
test and draft for model loading and merging logic, including 4-bit quantization support and LoRA adapter integration.
use it to make sure the enviroment is ok.
"""
import faulthandler
faulthandler.enable()

import sys
print("=== 底层追踪探针 ===", flush=True)

import os
# os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

print("1. 环境变量与基础库加载完成", flush=True)

print("2. 准备导入 torch...", flush=True)
import torch
print("✓ torch 导入完成", flush=True)

print("3. 准备导入 transformers...", flush=True)
# 深度导入，触发底层 accelerate 和 tokenizers 加载
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
print("✓ transformers 导入完成", flush=True)

print("4. 准备导入 accelerate...", flush=True)
import accelerate
print("✓ accelerate 导入完成", flush=True)

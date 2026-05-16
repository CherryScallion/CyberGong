# 快速参考指南

快速查找和使用项目的常见命令和代码片段。

## 命令行快速开始

### 下载模型

```bash
# 下载 Qwen2.5-1.5B（需网络）
python src/download_model.py

# 下载到自定义目录
python src/download_model.py --output-dir ./my-models/qwen

# 使用 CLI 下载（速度可能更快）
python src/download_model.py --use-cli
```

### 聊天推理

```bash
# 仅 Base Model
python src/chat.py

# Base + LoRA Adapter
python src/chat.py --adapter ./models/your-persona-lora

# 使用配置文件
python src/chat.py --config ./configs/custom.yaml

# 单轮推理（非交互）
python src/chat.py --prompt "你好"

# 禁用 4-bit 量化
python src/chat.py --no-4bit

# 自定义设备
python src/chat.py --device-map cpu
```

### 合并模型

```bash
# 合并 adapter 到 base model
python src/merge_lora.py

# 指定输出目录
python src/merge_lora.py --output-dir ./final-model

# 强制覆盖已存在的目录
python src/merge_lora.py --force

# 合并后优化
python src/merge_lora.py --optimize
```

## Python API 使用

### 加载模型

```python
from load_model import load_base_model, load_persona_adapter

# 加载 base model
model, tokenizer = load_base_model(
    model_dir="./models/Qwen2.5-1.5B",
    use_4bit=True,
    device_map="auto"
)

# 加载 adapter（可选）
model = load_persona_adapter(model, "./models/your-persona-lora")
```

### 聊天

```python
from chat import PersonaChat

chat = PersonaChat(model, tokenizer)

# 单轮对话
response = chat.generate("你好")

# 多轮对话（自动保存历史）
response1 = chat.generate("我是谁")
response2 = chat.generate("我刚才说了什么")  # 会考虑历史

# 清空历史
chat.clear_history()

# 保存对话
chat.save_conversation("output.json")

# 获取历史
history = chat.get_history()
```

### 合并模型

```python
from merge_lora import merge_and_unload

success = merge_and_unload(
    base_model_dir="./models/Qwen2.5-1.5B",
    adapter_dir="./models/your-persona-lora",
    output_dir="./models/merged-model"
)
```

### 工具函数

```python
from utils import (
    load_config,
    check_dir_exists,
    has_adapter,
    get_model_size_gb,
)

# 加载配置
config = load_config("./configs/infer.yaml")

# 检查目录
if check_dir_exists("./models/Qwen2.5-1.5B"):
    print("模型存在")

# 检查 adapter
if has_adapter("./models/my-adapter"):
    print("Adapter 有效")

# 获取模型大小
size_gb = get_model_size_gb("./models/Qwen2.5-1.5B")
print(f"模型大小: {size_gb:.2f} GB")
```

## 配置文件参考

### infer.yaml 完整示例

```yaml
# 模型路径
model:
  base_model_dir: ./models/Qwen2.5-1.5B
  adapter_dir: ./models/your-persona-lora
  merged_model_dir: ./models/merged-model
  hf_model_id: Qwen/Qwen2.5-1.5B

# 量化参数
quantization:
  use_4bit: true              # RTX 3060 推荐
  compute_dtype: bfloat16
  quant_type: nf4

# 生成参数
generation:
  max_new_tokens: 256         # 最大生成长度
  temperature: 0.7            # 0.0-2.0，越高越随机
  top_p: 0.9                  # nucleus sampling
  top_k: 50                   # top-k sampling
  repetition_penalty: 1.1     # 减少重复
  do_sample: true             # 是否采样
  num_beams: 1                # 1 = greedy, > 1 = beam search

# 聊天参数
chat:
  system_prompt: "You are a helpful assistant."
  max_history_length: 10
  timeout: 120

# 设备配置
device:
  device_map: auto
  offload_folder: ./offload
```

## 常见场景

### 场景 1：离线推理

前置条件：模型已完整下载

```python
from load_model import load_base_model
from chat import PersonaChat

# 可以断网运行
model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
chat = PersonaChat(model, tokenizer)
response = chat.generate("离线推理")
```

### 场景 2：低显存推理

适用于 < 4GB 显存

```python
from load_model import load_base_model

# 使用更激进的量化
model, tokenizer = load_base_model(
    "./models/Qwen2.5-1.5B",
    use_4bit=True,
    device_map="auto"  # 自动分页到 CPU
)
```

### 场景 3：CPU 推理

```python
from load_model import load_base_model

model, tokenizer = load_base_model(
    "./models/Qwen2.5-1.5B",
    use_4bit=False,
    device_map="cpu"
)
```

### 场景 4：批量推理

```python
from load_model import load_base_model
from chat import PersonaChat
import json

model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
chat = PersonaChat(model, tokenizer)

# 读取批量提示
prompts = json.load(open("prompts.json"))

results = []
for item in prompts:
    response = chat.generate(item["text"], update_history=False)
    results.append({"prompt": item["text"], "response": response})

# 保存结果
json.dump(results, open("results.json", "w"))
```

### 场景 5：集成到应用

```python
from load_model import load_base_model
from chat import PersonaChat

class MyApp:
    def __init__(self):
        self.model, self.tokenizer = load_base_model("./models/Qwen2.5-1.5B")
        self.chat = PersonaChat(self.model, self.tokenizer)
    
    def handle_user_input(self, text):
        return self.chat.generate(text)
    
    def get_chat_history(self):
        return self.chat.get_history()

app = MyApp()
response = app.handle_user_input("你好")
```

## 参数速查表

### 生成参数推荐值

| 场景 | max_tokens | temperature | top_p | 特点 |
|------|-----------|-------------|-------|------|
| 创意写作 | 512 | 0.9 | 0.95 | 多样性强 |
| 问题回答 | 256 | 0.7 | 0.90 | 平衡 |
| 代码生成 | 1024 | 0.2 | 0.95 | 确定性强 |
| 闲聊 | 256 | 0.8 | 0.90 | 自然流畅 |
| 翻译 | 256 | 0.0 | 1.0 | 最确定 |

### device_map 选项

| 值 | 适用场景 | 特点 |
|----|--------|------|
| auto | 任何场景 | 自动分配，推荐 |
| cpu | 低显存/CPU | 速度慢 |
| cuda | 单 GPU | 完整 GPU |
| cuda:0 | 多 GPU | 指定 GPU |

## 调试技巧

### 启用详细日志

```python
from utils import setup_logging

logger = setup_logging("DEBUG")

# 查看完整日志输出
```

### 检查显存使用

```python
import torch

print(f"已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"缓存: {torch.cuda.memory_cached() / 1024**3:.2f} GB")
print(f"总计: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
```

### 性能测试

```python
import time
from load_model import load_base_model
from chat import PersonaChat

model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
chat = PersonaChat(model, tokenizer)

# 测试推理时间
start = time.time()
response = chat.generate("测试")
elapsed = time.time() - start

print(f"推理耗时: {elapsed:.2f} 秒")
print(f"生成长度: {len(response)} 字符")
```

## 常见错误及解决

| 错误 | 原因 | 解决 |
|------|------|------|
| CUDA out of memory | 显存不足 | 使用 4-bit 量化 |
| FileNotFoundError | 模型文件缺失 | 运行 download_model.py |
| adapter_config.json 未找到 | Adapter 文件不完整 | 检查 adapter 目录 |
| 推理超级慢 | 使用 CPU | 检查 device_map 或安装 CUDA |
| 重复输出过多 | 生成参数问题 | 增加 repetition_penalty |

## 更多资源

- README.md：完整文档
- INSTALL.md：安装指南
- src/examples.py：详细代码示例
- configs/infer.yaml：配置文件参考

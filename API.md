# API 参考文档

完整的 API 参考，包含所有公开接口。

## 目录

- [load_model](#load_model)
- [chat](#chat)
- [merge_lora](#merge_lora)
- [utils](#utils)

---

## load_model

### load_base_model()

从本地目录加载 base model。

```python
def load_base_model(
    model_dir: str,
    use_4bit: bool = True,
    device_map: str = "auto",
    trust_remote_code: bool = True,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]
```

**参数:**
- `model_dir` (str): 本地模型目录路径
- `use_4bit` (bool): 是否使用 4-bit 量化，默认 True
- `device_map` (str): 设备分配方式，默认 "auto"
- `trust_remote_code` (bool): 是否信任远程代码，默认 True

**返回值:**
- Tuple[model, tokenizer]: 加载的模型和分词器

**异常:**
- `FileNotFoundError`: 模型目录不存在
- `ValueError`: 模型加载失败

**示例:**
```python
model, tokenizer = load_base_model("./models/Qwen2.5-1.5B")
```

---

### load_persona_adapter()

将 LoRA adapter 加载并挂载到 base model。

```python
def load_persona_adapter(
    base_model: AutoModelForCausalLM,
    adapter_dir: str,
) -> AutoModelForCausalLM
```

**参数:**
- `base_model` (AutoModelForCausalLM): 已加载的 base model
- `adapter_dir` (str): adapter 目录路径

**返回值:**
- AutoModelForCausalLM: 挂载了 adapter 的模型

**异常:**
- `FileNotFoundError`: adapter 目录不存在或文件不完整
- `ValueError`: adapter 加载失败

**示例:**
```python
model = load_persona_adapter(base_model, "./models/my-lora")
```

---

### load_merged_model()

加载已合并的模型（base + adapter）。

```python
def load_merged_model(
    merged_model_dir: str,
    use_4bit: bool = True,
    device_map: str = "auto",
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]
```

**参数:**
- `merged_model_dir` (str): 合并后的模型目录
- `use_4bit` (bool): 是否使用 4-bit 量化
- `device_map` (str): 设备分配方式

**返回值:**
- Tuple[model, tokenizer]: 加载的模型和分词器

**示例:**
```python
model, tokenizer = load_merged_model("./models/merged-persona-model")
```

---

### get_device_info()

获取当前设备信息。

```python
def get_device_info() -> Dict[str, Any]
```

**返回值:**
- Dict: 包含以下字段
  - `cuda_available` (bool): CUDA 是否可用
  - `cuda_count` (int): CUDA 设备数
  - `current_device` (int): 当前设备编号
  - `device_name` (str): 设备名称
  - `total_memory` (float): 总显存（GB）
  - `allocated_memory` (float): 已分配显存（GB）

**示例:**
```python
info = get_device_info()
print(f"显存: {info['total_memory']:.2f} GB")
```

---

## chat

### PersonaChat

个人风格聊天管理器。

```python
class PersonaChat:
    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        config: Dict = None,
    )
```

**参数:**
- `model`: 已加载的模型
- `tokenizer`: 分词器
- `config`: 配置字典（可选）

#### PersonaChat.generate()

生成回复。

```python
def generate(
    self,
    user_message: str,
    update_history: bool = True,
) -> str
```

**参数:**
- `user_message` (str): 用户输入
- `update_history` (bool): 是否更新聊天历史，默认 True

**返回值:**
- str: 生成的回复文本

**异常:**
- Exception: 生成失败

**示例:**
```python
chat = PersonaChat(model, tokenizer)
response = chat.generate("你好")
```

#### PersonaChat.clear_history()

清空聊天历史。

```python
def clear_history() -> None
```

**示例:**
```python
chat.clear_history()
```

#### PersonaChat.get_history()

获取聊天历史。

```python
def get_history() -> List[Dict[str, str]]
```

**返回值:**
- List[Dict]: 消息列表，每条包含 "role" 和 "content"

**示例:**
```python
history = chat.get_history()
for msg in history:
    print(f"{msg['role']}: {msg['content']}")
```

#### PersonaChat.save_conversation()

保存对话记录。

```python
def save_conversation(self, output_path: str) -> None
```

**参数:**
- `output_path` (str): 输出文件路径（JSON）

**示例:**
```python
chat.save_conversation("conversation.json")
```

---

## merge_lora

### merge_and_unload()

合并 LoRA adapter 与 base model，导出为独立模型。

```python
def merge_and_unload(
    base_model_dir: str,
    adapter_dir: str,
    output_dir: str,
    use_4bit: bool = False,
    device_map: str = "cpu",
) -> bool
```

**参数:**
- `base_model_dir` (str): base model 目录
- `adapter_dir` (str): adapter 目录
- `output_dir` (str): 输出目录
- `use_4bit` (bool): 是否使用 4-bit 量化，默认 False
- `device_map` (str): 设备，默认 "cpu"

**返回值:**
- bool: 是否成功

**异常:**
- FileNotFoundError: 目录不存在
- Exception: 合并失败

**示例:**
```python
success = merge_and_unload(
    "./models/Qwen2.5-1.5B",
    "./models/my-lora",
    "./models/merged"
)
```

---

### merge_and_optimize()

合并后进行优化。

```python
def merge_and_optimize(
    base_model_dir: str,
    adapter_dir: str,
    output_dir: str,
    use_4bit: bool = False,
    optimize: bool = True,
) -> bool
```

**参数:**
- 同 `merge_and_unload()`，额外参数：
- `optimize` (bool): 是否进行优化，默认 True

**返回值:**
- bool: 是否成功

**示例:**
```python
success = merge_and_optimize(
    "./models/Qwen2.5-1.5B",
    "./models/my-lora",
    "./models/merged",
    optimize=True
)
```

---

## utils

### load_config()

加载 YAML 配置文件。

```python
def load_config(config_path: str) -> Dict[str, Any]
```

**参数:**
- `config_path` (str): 配置文件路径

**返回值:**
- Dict: 配置字典

**异常:**
- FileNotFoundError: 文件不存在
- ValueError: 格式错误

**示例:**
```python
config = load_config("./configs/infer.yaml")
```

---

### check_file_exists()

检查文件是否存在。

```python
def check_file_exists(file_path: str, name: str = "") -> bool
```

**参数:**
- `file_path` (str): 文件路径
- `name` (str): 描述名称（可选）

**返回值:**
- bool: 文件是否存在

**示例:**
```python
if check_file_exists("./model.safetensors", "model"):
    print("模型文件存在")
```

---

### check_dir_exists()

检查目录是否存在。

```python
def check_dir_exists(dir_path: str, name: str = "") -> bool
```

**参数:**
- `dir_path` (str): 目录路径
- `name` (str): 描述名称（可选）

**返回值:**
- bool: 目录是否存在

**示例:**
```python
if check_dir_exists("./models", "models"):
    print("模型目录存在")
```

---

### get_adapter_config_path()

获取 adapter 配置文件路径。

```python
def get_adapter_config_path(adapter_dir: str) -> Optional[str]
```

**参数:**
- `adapter_dir` (str): adapter 目录

**返回值:**
- Optional[str]: 配置文件路径，不存在返回 None

**示例:**
```python
config_path = get_adapter_config_path("./my-adapter")
if config_path:
    print(f"配置文件: {config_path}")
```

---

### has_adapter()

检查目录是否包含有效的 adapter。

```python
def has_adapter(adapter_dir: str) -> bool
```

**参数:**
- `adapter_dir` (str): adapter 目录

**返回值:**
- bool: 是否有效的 adapter

**示例:**
```python
if has_adapter("./my-adapter"):
    # 加载 adapter
    model = load_persona_adapter(base_model, "./my-adapter")
```

---

### ensure_dir_exists()

确保目录存在，不存在则创建。

```python
def ensure_dir_exists(dir_path: str) -> None
```

**参数:**
- `dir_path` (str): 目录路径

**示例:**
```python
ensure_dir_exists("./output")
```

---

### get_model_size_gb()

计算模型目录大小。

```python
def get_model_size_gb(model_dir: str) -> float
```

**参数:**
- `model_dir` (str): 模型目录

**返回值:**
- float: 大小（GB）

**示例:**
```python
size = get_model_size_gb("./models/Qwen2.5-1.5B")
print(f"模型大小: {size:.2f} GB")
```

---

### format_bytes()

格式化字节大小。

```python
def format_bytes(bytes_size: int) -> str
```

**参数:**
- `bytes_size` (int): 字节数

**返回值:**
- str: 格式化字符串

**示例:**
```python
size_str = format_bytes(1024**3)  # "1.00 GB"
```

---

### setup_logging()

设置日志系统。

```python
def setup_logging(log_level: str = "INFO") -> logging.Logger
```

**参数:**
- `log_level` (str): 日志级别，默认 "INFO"

**返回值:**
- logging.Logger: Logger 实例

**示例:**
```python
logger = setup_logging("DEBUG")
logger.debug("调试信息")
```

---

## 配置对象结构

### config["model"]

```python
{
    "base_model_dir": str,      # Base model 目录
    "adapter_dir": str,          # Adapter 目录
    "merged_model_dir": str,     # 合并后模型目录
    "hf_model_id": str,          # HuggingFace 模型 ID
}
```

### config["quantization"]

```python
{
    "use_4bit": bool,            # 是否使用 4-bit 量化
    "use_8bit": bool,            # 是否使用 8-bit 量化
    "compute_dtype": str,        # 计算精度
    "quant_type": str,           # 量化类型
}
```

### config["generation"]

```python
{
    "max_new_tokens": int,       # 最大生成长度
    "temperature": float,        # 温度
    "top_p": float,              # Top-P
    "top_k": int,                # Top-K
    "repetition_penalty": float, # 重复惩罚
    "do_sample": bool,           # 是否采样
    "num_beams": int,            # Beam search 数量
}
```

### config["chat"]

```python
{
    "system_prompt": str,        # 系统提示
    "max_history_length": int,   # 最大历史长度
    "timeout": int,              # 超时（秒）
}
```

---

## 类型定义

```python
from typing import Tuple, Dict, List, Optional, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
```

---

## 版本信息

- **项目版本**: 1.0.0
- **PyTorch**: >= 2.0.0
- **Transformers**: >= 4.36.0
- **PEFT**: >= 0.7.0

---

更新于 2024-01-15
